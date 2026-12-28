"""Causal executor, verifier and runner regressions for the opt-in V5 mechanisms."""
from dataclasses import asdict, replace
import json
from unittest.mock import patch

import pytest

from hegel_contingency import contingency_arms as arms, lattice, revision_verifier
from hegel_contingency._native_kernel import use_lattice_backend
from hegel_contingency.continuation_bank import continuation_action
from hegel_contingency.contracts import Command
from hegel_contingency.guard import ManeuverPhase
from hegel_contingency.ipc_protocol import make_step
from hegel_contingency.receipts import canonical_digest
from hegel_contingency.track_s import DT, TrackSConfig, TrackSObservation, TrackSPlanner
from hegel_contingency.tree_compile import compile_tree
from hegel_contingency.triggers import evaluate_action_consistent_trigger

from test_ctrl01_front_sweeps import _observation, _track
from test_ctrl02_matrix import matrix
import test_ctrl02_witness as witness


_V5_OFF = dict(enable_track_memory=False, enable_v5_hidden_physics=False,
               enable_v5_locus_latch=False, enable_v5_unified_initiation=False)
_V42 = dict(enable_owned_revision=True, revision_yield_bank=True, enable_protective_handoff=True)
_V5_FULL = dict(**_V42, **dict.fromkeys(_V5_OFF, True))
_BASE = Command(1., 0., 0.)
_CONFIG = TrackSConfig(ego_brake_mps2=6., ego_delay_s=.3)
_FIRM = dict(mode="PREP", dv="FIRM", lat="ZERO", duration="FULL", gate="STANDARD")


def _tree_config(tmp_path, action=None, **options):
    """One supported V3 leaf with the same calibrated heavy-occluder guard as the parent replay."""
    tree = dict(schema="hegel-tree/1", library_version="v3",
                root=dict(leaf=action or continuation_action("FULL_ADMISSIBLE")))
    path = tmp_path / "tree.json"
    path.write_bytes(json.dumps(tree, sort_keys=True).encode())
    compiled = compile_tree(tree, library_version="v3")
    leaf = dict(status="ACTIVE_ELIGIBLE", eligible=True, n_families=4, n_independent_roots=4,
                n_towns=2, n_distinct_towns=2, category=["tree"], dimensions=["heavy"],
                center=[1.], shrinkage=.2, covariance=[[.01]], enter_radius=2., exit_radius=4.)
    support = dict(tree_sha256=compiled.tree_sha256, compiled_bytecode_digest=compiled.compiled_bytecode_digest,
                   leaves={"": leaf})
    return dict(arm="HEGEL_TREE", tree_json_path=str(path), leaf_support=support,
                library_version="v3", lane_verifier_version="actual_v1", monitor_version="predictive_v1",
                **options)


def _legacy_replay(config):
    worker = arms.UnifiedPolicyWorkerServer()
    reset = worker.handle(dict(cmd="reset", mode="contingency", episode_id="legacy", config=config))
    ego = _observation().ego
    rows = []
    for tick in range(35):
        tracks = []
        if 30 <= tick <= 32:
            tracks.append(_track("occluder", 25. - .65 * (tick - 30), 2.4))
        elif tick == 33:
            tracks.append(_track("pedestrian", 4., -1.4, 2.4))
        step = make_step(tick * 50_000_000, ego, tracks, [], [], [], [])
        offer = worker.handle(step)
        feedback = worker.handle(dict(cmd="feedback", applied=offer["u_selected"]))
        for row in (offer, feedback):
            row.pop("plan_ms")
            rows.append(row)
    return reset["settings_digest"], rows


def _legacy_config(label, tmp_path):
    if label in ("empty_v3_T1", "V4.2"):
        config = _tree_config(tmp_path, enable_owned_revision=label == "V4.2",
                              enable_protective_handoff=label == "V4.2")
    else:
        v2 = label == "B5"
        config = dict(arm=label, library_version="v2" if v2 else "v3",
                      lane_verifier_version="legacy" if v2 else "actual_v1", monitor_version="predictive_v1")
    return dict(config, ego_brake_mps2=6., ego_delay_s=.3, follower_brake_mps2=5.,
                follower_delay_s=1.3, follower_tail=True)


# Recorded at 4bcc33557. The second digest covers every deterministic offer and feedback
# field, including decision_state_digest, trace_digest and all four commands at every tick.
_LEGACY = {
    "B0": (
        "5b64fb2ff8795546e6ef37202fa78f57c984fc746a01b1dfb8d457d05d0eb779",
        "3074fe931cd3a13d5a3732059122c5a1c1f553b46f04ddd707a8b3810198794c"),
    "B0_emg": (
        "b9cf65cf6a02f3008b335dbc7f17eda09413400dd4844aff24409f00c945de2c",
        "45a323f3d01af5d9ad786f16542319f24936204ad625378d273e4127c4fe0ac8"),
    "B5": (
        "c91f03bce5c152b9755fdb732d2e47b96750da396cebad5bc391b4fb32d88e80",
        "f776d9c2fa53245117119772161664cecae4e0593997a9d8e6cc4c68c447fc77"),
    "G6": (
        "efc5062eef5d4b0d7db62fe8cde7f8ffed1f0798d12b9c10f54500160780fb80",
        "fda8d748470e81bcd6aaad81a7bf4853c572dfe4fc32f6cd9b90cdcf543b2b47"),
    "empty_v3_T1": (
        "1c162fda5e0c6d7447be9aa31b89628833446dad042fc3038bf910bcdf8d0bbe",
        "cb200884818746a88fa4c51eed883463dd6b84003b1a2f7b9b4a0d1d89e861bf"),
    "V4.2": (
        "d229b4d25e87d59d166190a9c2598f3aa00434ee4bae8da1cb147510d7a4c1dd",
        "15ad977ef07b7685634990871660969e00a833d127234d01256ea4b151053755"),
}


@pytest.mark.parametrize("label", _LEGACY)
def test_legacy_worker_receipts_are_bit_identical(tmp_path, label):
    config = _legacy_config(label, tmp_path)
    settings, rows = _legacy_replay(config)
    assert (settings, canonical_digest(rows)) == _LEGACY[label]
    assert _legacy_replay(dict(config, **_V5_OFF)) == (settings, rows)


def _step(executor, obs, *, applied=None, base=_BASE):
    receipt = executor.evaluate(obs, base)
    executor.advance(applied or receipt.u_selected)
    return receipt


@pytest.mark.parametrize("arm,monitor", [
    ("B0_emg", "predictive_v1"), ("B0_emg", "legacy_v0"), ("HEGEL_TREE", "predictive_v1"),
    ("G6", "predictive_v1"), ("B5", "predictive_v1"),
])
def test_crossing_dropout_stays_braked_and_replays_only_logged_observations(arm, monitor):
    ego = _observation(speed_mps=7.).ego
    packets = []
    for tick in range(8):
        tracks = [_track("pedestrian", 4. - .35*tick, -1.4 + .12*tick, 2.4)] if tick < 3 else []
        packets.append(make_step(tick*50_000_000, ego, tracks, [], [], [], []))

    def replay(enabled):
        executor = arms.UnifiedContingencyExecutor(arm, monitor_version=monitor, enable_track_memory=enabled)
        results = []
        for tick, packet in enumerate(packets):
            obs = TrackSObservation.from_step(packet)
            results.append(_step(executor, obs))
            assert executor.previous is obs
            assert executor.bindings["observation_digest"] == canonical_digest(dict(cmd="step", **asdict(obs)))
            if tick >= 3:
                assert obs.visible_front_tracks == ()
                if executor._front_history:
                    assert executor._front_history[-1][1]["visible_front_tracks"] == []
                assert not executor._bound
            if enabled:
                entry, = executor._track_memory
                assert entry["age_ticks"] == max(0, tick - 2)
                assert entry["raw_gap_m"] == pytest.approx(4. - .35*tick)
                assert entry["lateral_m"] == pytest.approx(-1.4 + .12*tick)
        return results

    legacy, held = replay(False), replay(True)
    assert all(r.u_selected.brake == 1. for r in legacy[:3])
    assert all(r.u_selected == _BASE for r in legacy[3:])
    assert all(r.u_selected.brake == 1. and r.u_selected.throttle == 0. for r in held)
    assert [r.trace_digest for r in held] == [r.trace_digest for r in replay(True)]


@pytest.mark.parametrize("arm", ["B0_emg", "HEGEL_TREE"])
def test_rear_follower_suppresses_only_ghosts_until_it_clears(arm):
    options = _V42 if arm == "HEGEL_TREE" else {}
    reference, memory = (arms.UnifiedContingencyExecutor(
        arm, _CONFIG, monitor_version="predictive_v1", enable_track_memory=enabled, **options)
        for enabled in (False, True))
    with patch.object(memory, "_shared_predictive_monitor", wraps=memory._shared_predictive_monitor) as monitor:
        for tick in range(5):
            front = [_track("pedestrian", 3.3, -1.38, 2.4)] if tick == 0 else []
            obs = _observation(*front, tick=tick, speed_mps=7., rears=(5.,) if tick < 4 else ())
            before, after = (_step(e, obs) for e in (reference, memory))
            assert memory._track_memory[0]["age_ticks"] == tick
            monitored = monitor.call_args.args[0]
            if tick < 4:
                assert monitored is obs
                assert replace(after, trace_digest=before.trace_digest) == before
                assert after.u_selected.brake == (1. if tick == 0 else 0.)
            else:
                assert not obs.visible_front_tracks and monitored.visible_front_tracks[0]["kind"] == "pedestrian"
                assert before.u_selected == _BASE and after.u_selected.brake == 1.


@pytest.mark.parametrize("arm", ["B5", "G6"])
def test_memory_protects_legacy_comparators_outside_an_owned_maneuver(arm):
    e = arms.UnifiedContingencyExecutor(arm, enable_track_memory=True)
    assert _step(e, _observation(_track("pedestrian", 3.3, -1.38, 2.4), tick=0)).u_selected.brake == 1.
    assert _step(e, _observation(tick=1)).u_selected.brake == 1.


def test_memory_expires_at_ninth_missing_frame_or_behind_ego_and_resets_on_time_gap():
    e = arms.UnifiedContingencyExecutor("B0_emg", monitor_version="predictive_v1", enable_track_memory=True)
    _step(e, _observation(_track("pedestrian", 3.3, -1.38, 2.4), tick=0, speed_mps=9.))
    for tick in range(1, 9):
        receipt = _step(e, _observation(tick=tick, speed_mps=9.))
        assert receipt.u_selected.brake == 1.
        assert e._track_memory[0]["age_ticks"] == tick
    assert e._track_memory[0]["raw_gap_m"] == pytest.approx(-.3)
    assert _step(e, _observation(tick=9, speed_mps=9.)).u_selected == _BASE
    assert e._track_memory == []
    for tick, gap, elapsed in ((10, .1, 2), (13, 10., 3), (17, 16.1, 1)):
        _step(e, _observation(_track("vehicle", gap, 0.), tick=tick, speed_mps=13.))
        _step(e, _observation(tick=tick + elapsed, speed_mps=13.))
        assert e._track_memory == []


def test_same_class_matching_reacquisition_and_ego_relative_motion():
    e = arms.UnifiedContingencyExecutor("B0_emg", enable_track_memory=True)
    _step(e, _observation(_track("cyclist", 7., -3.5, 2.), _track("cyclist", 8., .5, 3.),
                          _track("vehicle", 8., .5, 3.), _track("pedestrian", 16., 4., 1.), tick=0))
    _step(e, _observation(_track("cyclist", 7.5, .4, 3.), tick=1, lateral_offset_m=.1))
    live, crossing, vehicle = e._track_memory
    assert live["age_ticks"] == 0 and vehicle["kind"] == "vehicle"
    assert crossing["lateral_m"] == pytest.approx(-3.5)
    assert vehicle["raw_gap_m"] == 7.5 and vehicle["lateral_m"] == pytest.approx(.4)
    _step(e, _observation(_track("cyclist", 5.7, -3.3, 2.), tick=2))
    assert [t["age_ticks"] for t in e._track_memory] == [0, 1, 2]


@pytest.mark.parametrize("rears", [(), (18.,)])
def test_nominal_occluder_only_has_no_ghosts_or_control_changes(rears):
    original, v5 = (arms.UnifiedContingencyExecutor(
        "HEGEL_TREE", monitor_version="predictive_v1", enable_track_memory=enabled) for enabled in (False, True))
    for tick in range(4):
        obs = _observation(_track("occluder", 20. - tick, 3.5), tick=tick, rears=rears)
        assert v5._update_track_memory(obs, DT) == ()
        with patch.object(v5, "_shared_predictive_monitor", wraps=v5._shared_predictive_monitor) as monitor:
            before, after = _step(original, obs), _step(v5, obs)
        assert monitor.call_args.args[0] is obs
        assert not v5._track_memory
        assert (before.u_proposed, before.u_selected, before.arbitration_reason) == (
            after.u_proposed, after.u_selected, after.arbitration_reason)
        assert original.telemetry() == v5.telemetry()


def test_braking_estimate_uses_fresh_observations_and_applied_feedback_only():
    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", _CONFIG, enable_v5_hidden_physics=True)
    assert e._front_stop_decel() == 3.8  # initial gear zero
    brake = Command(0., 0., 1., gear=1)
    for tick in range(7):
        _step(e, _observation(tick=tick, speed_mps=15.2 - .2*tick), applied=brake)
        assert e._measured_brake_decel is None and e._front_stop_decel() is None
    _step(e, _observation(tick=7, speed_mps=13.9), applied=replace(brake, brake=.9))
    assert e._measured_brake_decel == 3.5  # lower clip
    assert e._front_stop_decel() == pytest.approx(3.5)
    _step(e, _observation(tick=8, speed_mps=13.702), applied=brake)
    # 3.96 m/s² at 90% gives 4.4, averaged with the previous 3.5.
    assert e._front_stop_decel() == pytest.approx(3.95)
    _step(e, _observation(tick=9, speed_mps=13.302), applied=brake)
    assert e._measured_brake_decel == pytest.approx(4.975)  # upper clip at 6.
    assert e._front_stop_decel() is None


@pytest.mark.parametrize("decel,estimate,gain", [(3.81, 3.81, 3.8), (3.65, 3.65, 3.65), (3., 3.5, 3.5)])
def test_gear_zero_measured_brake_and_actuator_gain(decel, estimate, gain):
    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", _CONFIG, enable_v5_hidden_physics=True)
    for tick in range(8):
        obs = _observation(tick=tick, speed_mps=15. - tick * DT * decel)
        _step(e, obs, applied=Command(0., 0., 1., gear=0))
    assert e._measured_brake_decel == pytest.approx(estimate)
    assert e._front_stop_decel() == pytest.approx(gain)
    prep = arms._Preparation(lattice.GRID[16], 0, 15., 0., 0.,
                             protective_decel_mps2=-2., speed_floor_mps=13.)
    assert e._owned_command(obs, None, prep, _BASE).brake == pytest.approx(2. / gain)
    e.advance(replace(_BASE, gear=1))
    assert e._front_stop_decel() is None


def test_measured_braking_starts_a_fresh_estimate_after_a_gear_change():
    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", _CONFIG, enable_v5_hidden_physics=True)
    brake = Command(0., 0., 1., gear=0)
    for tick in range(8):
        _step(e, _observation(tick=tick, speed_mps=15. - tick * DT * 4.), applied=brake)
    assert e._measured_brake_gear == 0 and e._measured_brake_decel == pytest.approx(4.)
    assert e._front_stop_decel() == 3.8

    # The last warmup interval still belongs to gear zero. Feedback then shifts to first.
    first = replace(brake, gear=1)
    speed = 15. - 8 * DT * 4.
    with patch.object(e, "_offer", wraps=e._offer) as offer:
        _step(e, _observation(tick=8, speed_mps=speed), applied=first)
        assert offer.call_args.args[-1]["v5_measured_brake_gear"] == 0
        assert e._front_stop_decel() is None
        _step(e, _observation(tick=9, speed_mps=speed - DT * 6.2), applied=first)
        assert offer.call_args.args[-1]["v5_measured_brake_gear"] == 1
    # The first healthy sample clips to the nominal brake without averaging with 4.
    assert e._measured_brake_decel == pytest.approx(_CONFIG.ego_brake_mps2)
    assert e._front_stop_decel() is None


def test_lagged_quintic_brake_ramp_cannot_lower_gear_zero_stop_decel():
    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", _CONFIG, enable_v5_hidden_physics=True)
    speed = 16.
    pedals = [.1 + .6 * arms._quintic(i / 20) for i in range(21)]
    for tick, pedal in enumerate(pedals):
        # The speed drop trails the pedal by three ticks during the yield.
        speed -= DT * 3.8 * pedals[max(0, tick - 1 - 3)]
        _step(e, _observation(tick=tick, speed_mps=speed), applied=Command(0., 0., pedal))
        assert e._measured_brake_decel is None and e._front_stop_decel() == 3.8


@pytest.mark.parametrize("delay,window", [(.22, 6), (.30, 7)])
def test_brake_estimate_waits_for_the_entire_speed_interval(delay, window):
    config = replace(_CONFIG, ego_delay_s=delay)
    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", config, enable_v5_hidden_physics=True)
    full = Command(0., 0., 1., gear=1)
    for tick in range(window + 1):
        # Feedback follows evaluation. The weak first pedal can still affect this speed delta.
        obs = _observation(tick=tick, speed_mps=15. - .09 * tick)
        _step(e, obs, applied=full if tick else replace(full, brake=.3))
        assert e._measured_brake_decel is None and e._front_stop_decel() is None
    assert e._v5_brake_window.maxlen == window
    speed = obs.ego["speed_mps"] - config.ego_brake_mps2 * DT
    _step(e, _observation(tick=window + 1, speed_mps=speed), applied=full)
    assert e._measured_brake_decel == pytest.approx(6.) and e._front_stop_decel() is None


def test_near_full_braking_requires_every_delay_slot():
    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", _CONFIG, enable_v5_hidden_physics=True)
    for pedal in (.849, .85, 1., 1., 1., 1., .9):
        e.advance(Command(0., 0., pedal, gear=1))
    e.previous = _observation(tick=0, speed_mps=13.)
    dv = .9 * 4.5 * DT
    _step(e, _observation(tick=1, speed_mps=13. - dv), applied=Command(0., 0., .9, gear=1))
    assert e._measured_brake_decel is None
    # Only now has the .849 command left the steady-braking window.
    _step(e, _observation(tick=2, speed_mps=13. - 2. * dv), applied=Command(0., 0., .9, gear=1))
    assert e._measured_brake_decel == pytest.approx(4.5)
    assert e._front_stop_decel() == pytest.approx(4.5)


def test_gear_zero_still_requires_yield_when_config_already_caps_the_brake():
    config = replace(_CONFIG, ego_brake_mps2=3.8)
    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", config, enable_v5_hidden_physics=True)
    assert e._front_stop_decel() == 3.8
    assert not e._library_physics()["allow_hidden_rolling"]


@pytest.mark.parametrize("tick,speed,brake,throttle,stale", [
    (2, 13., 1., 0., None), (1, 6., 1., 0., None), (1, 13., .899, 0., None),
    (1, 13., 1., .011, None), (1, 13., 1., 0., 0), (1, 13., 1., 0., 1),
])
def test_no_estimate_from_invalid_braking_samples(tick, speed, brake, throttle, stale):
    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", _CONFIG, enable_v5_hidden_physics=True)
    for _ in range(6):
        e.advance(Command(0., 0., 1., gear=1))
    for i in (0, tick):
        obs = _observation(tick=i, speed_mps=speed - .2*i)
        if stale == i:
            obs = replace(obs, packets=tuple(p for p in obs.packets if p.sensor != "speed"))
        _step(e, obs, applied=Command(throttle, 0., brake, gear=1))
    assert e._measured_brake_decel is None


@pytest.mark.parametrize("dv,tau,total", [(.4, .2, .4), (3.8 * .38, .38, .76), (8., .38, 8. / 3.8 + .38)])
def test_trapezoid_dv_continuous_speed_and_deceleration(dv, tau, total):
    def drop(t):
        return arms._trapezoid_dv(t, dv, 3.8, 10.)

    assert arms._trapezoid_dv(1., 0., 3.8, 10.) == arms._trapezoid_dv(1., -1., 3.8, 10.) == 0.
    assert drop(-DT) == drop(0.) == 0.
    assert total < 2.5 and drop(total - .001) < dv == drop(total) == drop(2.5)
    # Check the value and both one-sided slopes at each join, including a zero-length hold.
    eps = 1.e-6
    for t, value, slope in ((0., 0., 0.), (tau, 5. * tau**2, 10. * tau),
                            (total - tau, dv - 5. * tau**2, 10. * tau), (total, dv, 0.)):
        assert drop(t) == pytest.approx(value, abs=1.e-12)
        for h in (-eps, eps):
            assert (drop(t + h) - drop(t)) / h == pytest.approx(slope, abs=1.e-5)
    previous = 0.
    for tick in range(51):
        start, end = drop(tick * DT), drop((tick + 1) * DT)
        assert 0. <= start <= end <= dv
        decel = (end - start) / DT
        assert decel <= 3.8 + 1.e-12
        assert abs(decel - previous) <= 10. * DT + 1.e-12
        previous = decel


@pytest.mark.parametrize("gear", [0, 1])
def test_grid_and_unsaturated_yields_keep_exact_quintic(gear):
    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", _CONFIG, enable_v5_hidden_physics=True)
    base = replace(_BASE, gear=gear)
    # Sample the reference at independent times without seeding a previous throttle command.
    e.last_applied = base
    assert e._front_stop_decel() == (3.8 if gear == 0 else None)
    gain = 3.8 if gear == 0 else _CONFIG.ego_brake_mps2
    levels = (4.5,) if gear == 0 else (4.5, 5.5, 6.5, 8.)
    yields = tuple(lattice.PreventiveContract(f"dv{dv:g}/y0/yield", dv, 0., 1.) for dv in levels)
    _assert_quintic_braking(e, base, gain, lattice.GRID_V3 + yields)


def test_grid_keeps_exact_quintic_at_minimum_measured_brake_gain():
    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", _CONFIG, enable_v5_hidden_physics=True)
    e._measured_brake_decel = 3.5
    _assert_quintic_braking(e, _BASE, 3.5, lattice.GRID_V3)


def _assert_quintic_braking(e, base, gain, contracts):
    for q in contracts:
        prep = arms._Preparation(q, 0, 16., 0., 0.)
        duration = 2.5 * q.duration_fraction
        for tick in range(51):
            t = tick * arms._TICK_NS * 1.e-9
            start, end = arms._quintic(t / duration), arms._quintic((t + DT) / duration)
            obs = _observation(tick=tick, speed_mps=16. - q.delta_v * start)
            command = e._owned_command(obs, None, prep, base)
            # The dv3 early quintic peaks at 3.75 m/s², above the minimum gain.
            assert command.brake == min(1., q.delta_v * (end - start) / DT / gain), (q.contract_id, tick)


@pytest.mark.parametrize("dv", [5.5, 6.5, 8.])
def test_saturated_yield_tracks_jerk_limited_drop_with_degraded_brake(dv):
    q = lattice.PreventiveContract(f"dv{dv:g}/y0/yield", dv, 0., 1.)
    prep = arms._Preparation(q, 61 * arms._TICK_NS, 16.16, 0., 0.)
    speed, previous = prep.v0, 0.
    for tick in range(50):
        obs = _observation(tick=61 + tick, speed_mps=speed)
        command = prep.command(obs, _BASE, _CONFIG, brake_gain=3.8, prev_accel=previous)
        accel = 3. * command.throttle - 3.8 * command.brake
        assert abs(accel - previous) <= 10. * DT + 1.e-12
        if tick == 8:
            assert command.brake == pytest.approx(1.)
        speed += accel * DT
        drop = arms._trapezoid_dv((tick + 1) * DT, dv, 3.8, 10.)
        assert speed == pytest.approx(prep.v0 - drop, abs=1.e-12)
        previous = accel
    assert speed == pytest.approx(prep.v0 - dv, abs=1.e-12)


@pytest.mark.parametrize("owned,initial,updated,switch", [
    (False, 3.5, 3.8, 31), (True, 3.8, 4.2, 31), (True, 3.8, 4.2, 35),
])
def test_executor_limits_yield_jerk_across_brake_gain_update(owned, initial, updated, switch):
    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", _CONFIG, enable_v5_hidden_physics=True,
                                       enable_owned_revision=owned)
    q = lattice.PreventiveContract("dv5.5/y0/yield", 5.5, 0., 1.)
    e.machine.phase = ManeuverPhase.COMMITTED
    e.preparation = arms._Preparation(q, 0, 16., 0., 0.)
    speed, previous = e.preparation.v0, 0.
    base = replace(_BASE, gear=1)
    # Feed back coast to distinguish the previous issue from delayed actuation.
    coast = Command(0., 0., 0., gear=1)
    peak = 0.
    for tick in range(50):
        gain = initial if tick < switch else updated
        e._measured_brake_decel = gain
        obs = _approach(tick, 38., speed=speed, accel=previous)
        receipt = _step(e, obs, base=base, applied=coast)
        assert e._front_stop_decel() == gain and e.machine.phase == ManeuverPhase.COMMITTED
        command = receipt.u_selected
        assert command == receipt.u_proposed
        accel = 3. * command.throttle - gain * command.brake
        peak = max(peak, abs(accel - previous) / DT)
        speed += accel * DT
        previous = accel
    assert peak == pytest.approx(lattice.KinematicEnvelope().j_max, abs=1.e-9)


def test_extended_yield_limits_jerk_after_red_light_base_braking(tmp_path):
    e = _ready_tree(tmp_path, action=dict(_FIRM, duration="EARLY"), **_V5_FULL)
    planner = TrackSPlanner(_CONFIG)
    red = _observation(tick=30, speed_mps=16., red_light_stop_dist_m=26.1486)
    previous = _step(e, red, base=planner.propose(red)).u_selected
    assert e.machine.phase == ManeuverPhase.BASE and previous.brake == pytest.approx(.627460)
    planner.apply_feedback(previous)

    obs = _approach(31, 32.5, 3.85, 16., 0., red_light_stop_dist_m=25.589)
    command = _step(e, obs, base=planner.propose(obs)).u_selected
    assert e.machine.phase == ManeuverPhase.PREPARING and e.selected_contract_id == "dv8/y0/yield"
    assert previous.gear == command.gear == 0
    jerk = 3.8 * abs(command.brake - previous.brake) / DT
    assert jerk <= lattice.KinematicEnvelope().j_max
    assert jerk == pytest.approx(2.65, abs=.01)


@pytest.mark.parametrize("options", [
    _V5_FULL, dict(enable_v5_hidden_physics=True, enable_owned_revision=False),
], ids=["V5_full", "standalone"])
@pytest.mark.parametrize("dv", [5.5, 8.])
def test_extended_yield_limits_jerk_when_gear_recovers(tmp_path, options, dv):
    e = _ready_tree(tmp_path, action=_FIRM, **options)
    q = lattice.PreventiveContract(f"dv{dv:g}/y0/yield", dv, 0., 1.)
    e.machine.phase = ManeuverPhase.COMMITTED
    e.owner_leaf = e.tree.ownership.update("COMMITTED", "")
    e.preparation = arms._Preparation(q, 59 * arms._TICK_NS, 16., 0., 0.)
    speed, previous, peak = e.preparation.v0, 0., 0.
    for tick in range(59, 109):
        obs = _approach(tick, 38., speed=speed, accel=previous)
        receipt = e.evaluate(obs, replace(_BASE, gear=e.last_applied.gear))
        assert e.machine.phase == ManeuverPhase.COMMITTED and e.preparation.revision is None
        assert e._front_stop_decel() == (3.8 if tick < 68 else None)
        command = receipt.u_selected
        assert command == receipt.u_proposed
        gain = 3.8 if tick < 68 else _CONFIG.ego_brake_mps2
        accel = 3. * command.throttle - gain * command.brake
        peak = max(peak, abs(accel - previous) / DT)
        if tick == 68:
            assert (previous, accel) == pytest.approx((-3.8, -3.3))
        # The gear change in tick 67 feedback first affects the tick 68 command.
        e.advance(replace(command, gear=int(tick >= 67)))
        speed += accel * DT
        previous = accel
    assert peak <= lattice.KinematicEnvelope().j_max + 1.e-9


@pytest.mark.parametrize("backend,required", [("python_reference", "0"), ("c99_lattice_v1", "1")])
def test_revised_extended_yield_limits_jerk_when_gear_recovers(tmp_path, backend, required):
    # Direct degraded initiation starts the standard preparation early enough for the later revision.
    config = _tree_config(tmp_path, _FIRM, **asdict(_CONFIG), **dict(_V5_FULL, enable_v5_unified_initiation=False))
    with patch.dict("os.environ", HC_REQUIRE_NATIVE_BACKEND=required), use_lattice_backend(backend):
        worker = matrix._tree_worker()
        worker.handle(dict(cmd="reset", episode_id="revised_yield", mode="contingency", config=config))
        speed, gap, previous, peak = 13., 32., 0., 0.
        for tick in range(42 + 50):  # Warm up, then run the full 2.5 s preparation.
            if tick == 59:
                gap -= 2.5
            obs = _observation(tick=tick) if tick < 42 else _approach(tick, gap, 3.2, speed, previous)
            step = make_step(obs.decision_ns, obs.ego, list(obs.visible_front_tracks), [], [], [], [])
            offer = worker.handle(step)
            if tick >= 42:
                assert offer["selected_contract_id"] == ("dv2/y0/full" if tick < 59 else "dv5.5/y0/yield")
            if tick == 68:
                prep = worker.executor.preparation
                assert prep.contract.contract_id == "dv2/y0/full"
                assert prep.revision.target_contract_id == "dv5.5/y0/yield"
                assert previous == pytest.approx(-3.8)

            # Tick 67 feedback restores the nominal gain for the next command.
            assert worker.executor._front_stop_decel() == (3.8 if tick < 68 else None)
            gain = 3.8 if tick < 68 else _CONFIG.ego_brake_mps2
            command = offer["u_selected"]
            accel = 3. * command["throttle"] - gain * command["brake"]
            peak = max(peak, abs(accel - previous) / DT)
            worker.handle(dict(cmd="feedback", applied=dict(command, gear=int(tick >= 67))))
            if tick >= 42:
                gap -= DT * (speed + .5 * DT * accel)
                speed += DT * accel
            previous = accel
    assert peak <= lattice.KinematicEnvelope().j_max + 1.e-9


def test_standalone_hidden_physics_checks_executable_yield_against_new_follower():
    config = replace(_CONFIG, rear_buffer_m=1.5)
    e = arms.UnifiedContingencyExecutor(
        "HEGEL_TREE", config, enable_v5_hidden_physics=True, enable_v5_unified_initiation=True,
        enable_owned_revision=False, enable_protective_handoff=False)
    q = lattice.PreventiveContract("dv6.5/y0/yield", 6.5, 0., 1.)
    prep = arms._Preparation(q, 0, 16., 0., 0., override_s=1.55)
    # The follower first appears after six commands, before the ego speed responds.
    for tick in range(6):
        obs = _observation(tick=tick, speed_mps=prep.v0)
        e.advance(e._owned_command(obs, None, prep, _BASE))
    obs = replace(_approach(tick=6, gap=37., speed=prep.v0, accel=0.),
                  visible_rear_tracks=(_track("vehicle", 5., 0., 3.),))
    scene = arms.observation_to_scene_geometry(obs, config, rear_mode=e.rear_mode)
    command = e._owned_command(obs, scene, prep, _BASE)
    assert e._rear_check(obs, scene, prep, False)
    assert e.rear_margin_m == pytest.approx(.109, abs=.001)
    assert e._command_rear_check(obs, scene, prep, command) is False
    assert e.rear_feasible is False and e.rear_margin_m < 0.


def test_preventive_brake_gain_matches_yield_and_preserves_stronger_base():
    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", _CONFIG, enable_v5_hidden_physics=True)
    q = lattice.PreventiveContract("dv4.5/y0/yield", 4.5, 0., 1.)
    prep = arms._Preparation(q, 0, 16., 0., 0.)
    obs = _observation(tick=16, speed_mps=16. - q.delta_v * arms._quintic(.8 / 2.5))
    nominal = prep.command(obs, _BASE, _CONFIG)
    requested = 6. * nominal.brake
    assert requested == pytest.approx(2.639, abs=.001)
    weak = e._owned_command(obs, None, prep, _BASE)
    assert weak.throttle == 0. and weak.brake == pytest.approx(requested / 3.8)
    # A 60% pedal only looks stronger under the nominal gain.
    assert e._owned_command(obs, None, prep, Command(0., 0., .6)) == weak
    strong = Command(0., .1, .9)
    assert e._owned_command(obs, None, prep, strong) == strong
    assert e._owned_command(_observation(tick=16, speed_mps=17.), None, prep, _BASE).brake == 1.
    e.advance(replace(nominal, gear=1))
    assert e._front_stop_decel() is None
    assert e._owned_command(obs, None, prep, _BASE) == nominal
    # Without a prior issue, the healthy brake must release from the applied pedal at j_max.
    previous = Command(0., 0., requested / 4.5, gear=1)
    e.advance(previous)
    step = lattice.KinematicEnvelope().j_max * DT / _CONFIG.ego_brake_mps2
    assert e._owned_command(obs, None, prep, _BASE).brake == pytest.approx(previous.brake - step)
    e._measured_brake_decel = 4.5
    assert e._owned_command(obs, None, prep, _BASE).brake == pytest.approx(requested / 4.5)
    e._measured_brake_decel = 4.8
    assert e._front_stop_decel() is None


@pytest.mark.parametrize("issued", [True, False])
def test_revision_jerk_limit_uses_physical_previous_braking(issued):
    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", _CONFIG, enable_v5_hidden_physics=True,
                                       enable_owned_revision=True)
    previous = Command(0., 0., 2.4 / 3.8)
    if issued:
        _step(e, _observation(tick=15), base=previous, applied=_BASE)
        assert e._v42_last_issued_accel == -6. * previous.brake
    else:
        e.advance(previous)
    revision = revision_verifier.RevisionOverlay(750_000_000, 1.75, 1., 0., "dv3/y0/full", "")
    prep = arms._Preparation(lattice.GRID[16], 0, 13., 0., 0., revision=revision)
    command = e._owned_command(_observation(tick=16, speed_mps=16.), None, prep, _BASE)
    assert command.brake * 3.8 == pytest.approx(2.4 + lattice.KinematicEnvelope().j_max * DT)


def test_bounded_hold_counts_queued_braking_once_and_keeps_measured_acceleration():
    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", _CONFIG, enable_v5_hidden_physics=True)
    obs = _observation(accel_mps2=-1.)
    command = Command(0., 0., 2.4 / 3.8)
    e.advance(command)
    assert e._queued_braking_dv(obs) == pytest.approx(-(.3 - DT) - 2.4 * DT)
    for _ in range(5):
        e.advance(command)
    assert e._queued_braking_dv(obs) == pytest.approx(-2.4 * .3)
    assert tuple(e._queued_accels) == (-6. * command.brake,) * 6


def _scene(obs):
    return arms.observation_to_scene_geometry(obs, _CONFIG, lane_verifier_version="actual_v1",
                                               rear_mode="candidate_conditioned")


def _approach(tick=30, gap=21., y=2.4, speed=15.5, accel=-2.6, **kwargs):
    return _observation(_track("occluder", gap, y), tick=tick, speed_mps=speed, accel_mps2=accel, **kwargs)


def test_hidden_rolling_suppression_removes_phantom_base_and_delayed_shift():
    scene = _scene(_approach(gap=15., y=-3.02, accel=0.))
    mask = {"dv3/y0/full", "dv3/y0.4/full"}
    legacy = lattice.build_nested_delay_library(scene, lattice.GRID_V3, conditional_recovery=True)
    decision = evaluate_action_consistent_trigger(legacy, .6, mask=mask)
    assert legacy.evaluations[0].continuation_mode == "CONTINUE_CLEAR"
    assert legacy.evaluations[0].status == lattice.Feasibility.FEASIBLE
    assert decision.u_b0 > .6 and decision.reason == "delayed_option_superior"
    assert decision.best_wait_policy_id == "dv0/y0.4/full@0.25"
    for decel in (None, 4.2):
        stop = lattice.build_nested_delay_library(scene, lattice.GRID_V3, conditional_recovery=True,
                                                  front_stop_decel=decel, allow_hidden_rolling=False)
        assert all(r.continuation_mode == "STOP" for r in stop.evaluations)
        assert stop.evaluations[0].status == lattice.Feasibility.PHYSICALLY_INFEASIBLE
        decision = evaluate_action_consistent_trigger(stop, .6, mask=mask)
        assert decision.u_b0 == .4 and decision.reason == "no_immediate_contract"
        assert "dv0/y0.4/full@0.25" not in stop.pools[.25]


@pytest.mark.parametrize("verify", [lattice.evaluate_backward_library, lattice.evaluate_forward_library])
def test_hidden_stop_cannot_pass_before_crossing_but_can_clear_a_solid(verify):
    scene = _scene(_approach(gap=21., y=4.4, accel=0.))
    options = dict(contracts=lattice.GRID[:1], conditional_recovery=True, front_stop_decel=4.2)
    passed, = verify(scene, **options)
    assert passed.continuation_mode == "STOP" and passed.front_margin > 0.
    assert passed.status == lattice.Feasibility.FEASIBLE
    blocked, = verify(scene, allow_hidden_rolling=False, **options)
    assert blocked.status == lattice.Feasibility.PHYSICALLY_INFEASIBLE
    assert blocked.continuation_mode == "STOP" and blocked.reason == "front"
    assert blocked.front_margin < 0. and blocked.utility == 0.
    if verify is lattice.evaluate_backward_library:
        lower, upper = passed.speed_intervals
        assert upper[0] < scene.ego.v0 and blocked.speed_intervals == (lower,)
    # A stationary solid already behind the ego still clears by its far face.
    behind = lattice.OccluderBox(-6., -5., -1., 1.)
    assert verify(replace(scene, extra_solids=(behind,)), allow_hidden_rolling=False, **options) == (blocked,)


@pytest.mark.parametrize("verify", [lattice.evaluate_backward_library, lattice.evaluate_forward_library])
def test_degraded_stop_scores_only_verified_preparations_at_nominal_scale(verify):
    # Reveal plus reaction is exactly T, so retained progress is identical
    # under both brakes and only the front term can change the score.
    ego = lattice.KinematicEnvelope()
    grid = (lattice.GRID[0], lattice.PreventiveContract("dv4.5/y0/yield", 4.5, 0., 1.),
            next(q for q in lattice.GRID_V3 if q.contract_id == "dv0/y0.15/full"))

    def compare(near):
        box = lattice.CorridorObstacle(near + 2.35, near + 3.15, -.4, .4, t_onset=2.2)
        scene = lattice.SceneGeometry(ego, box, occluder=lattice.OccluderBox(15., 18., 2., 4.))
        return tuple(verify(scene, grid, (0.,), front_stop_decel=br, allow_hidden_rolling=False)
                     for br in (None, 4.2))

    nominal, weak = compare(34.)
    assert nominal[1].front_margin > 0. > weak[1].front_margin
    assert weak[1].reason == "front" and weak[1].utility == 0.
    nominal, weak = compare(36.5)
    assert weak[0].utility == 0. and weak[1].status == lattice.Feasibility.FEASIBLE
    assert weak[1].front_margin == pytest.approx(36.5 - (13. - 4.5/2)*2.5 - 8.5**2/(2*4.2))
    assert weak[1].front_margin < nominal[1].front_margin
    assert weak[1].utility == pytest.approx(nominal[1].utility, abs=1.e-12)
    if verify is lattice.evaluate_backward_library:
        assert weak[1].speed_intervals[0][1] < nominal[1].speed_intervals[0][1]
    nominal, weak = compare(54.)
    assert weak[0].utility == pytest.approx(.5 + .05*weak[0].front_margin)
    assert weak[0].utility < nominal[0].utility
    assert weak[2].front_margin == weak[0].front_margin
    assert weak[2].utility == pytest.approx(nominal[2].utility, abs=1.e-12)


def test_nonstandard_stop_flags_keep_both_verifiers_on_python_and_restore_native_dispatch():
    scene = _scene(_approach(rears=(50.,)))
    with use_lattice_backend("c99_lattice_v1"), patch.object(
            lattice._native_kernel, "_library", wraps=lattice._native_kernel._library) as dispatch:
        for verify in (lattice.evaluate_backward_library, lattice.evaluate_forward_library):
            for opts in (dict(front_stop_decel=4.2), dict(allow_hidden_rolling=False)):
                verify(scene, lattice.GRID[:2], (0.,), conditional_recovery=True, **opts)
        dispatch.assert_not_called()
        lattice.evaluate_backward_library(scene, lattice.GRID[:2], (0.,), conditional_recovery=True)
        assert dispatch.called


@pytest.mark.parametrize("obs", [
    _approach(gap=15., y=-3.02, accel=0., rears=(50.,)),
    _observation(_track("pedestrian", 15., -4.1, 2.), speed_mps=15.5),
])
def test_visible_actor_or_rear_conflict_keeps_rolling_recovery(obs):
    scene = _scene(obs)
    options = dict(conditional_recovery=True, front_stop_decel=4.2)
    rows = lattice.evaluate_backward_library(scene, allow_hidden_rolling=False, **options)
    assert rows == lattice.evaluate_backward_library(scene, **options)
    assert rows[0].continuation_mode == "CONTINUE_CLEAR"
    assert rows[0].status == lattice.Feasibility.FEASIBLE


@pytest.mark.parametrize("verify", [lattice.evaluate_backward_library, lattice.evaluate_forward_library])
def test_longer_front_stop_preserves_full_brake_rear_and_owned_checks(verify):
    scene = _scene(_observation(_track("pedestrian", 22., 0.), speed_mps=13., rears=(26.,)))
    q = lattice.GRID[22]
    grid = (lattice.GRID[0], q)
    old, new = (verify(scene, grid, front_stop_decel=br) for br in (None, 4.2))
    assert new[1].front_margin < 0. < old[1].front_margin
    assert new[1].handback_s > old[1].handback_s
    assert scene.ego.max_decel == 6.
    for a, b in zip(old, new, strict=True):
        assert a.rear_margin == pytest.approx(b.rear_margin, abs=1.e-10)
        assert a.analytic_rear_gap == pytest.approx(b.analytic_rear_gap, abs=1.e-10)
        assert a.continuous_rear_gap == pytest.approx(b.continuous_rear_gap, abs=1.e-10)
    prep = arms._Preparation(q, 0, 13., 0., 0., override_s=.3)
    for br, contact in ((None, False), (4.2, True)):
        assert lattice.committed_front_contact(scene, q, 0., 0., 0., .3, front_stop_decel=br) is contact
        assert revision_verifier.revised_front_contact(scene, prep, 0., front_stop_decel=br) is contact


def test_owned_yield_extension_retains_full_brake_follower_evidence():
    ego = lattice.KinematicEnvelope(v0=13.643, a0=-.614, rho=.3, sigma=.1, max_decel=6.,
                                    lane_verifier_version="actual_v1")
    scene = lattice.SceneGeometry(ego, lattice.CorridorObstacle(29.5, 30.5, -.4, .4, t_onset=1.1),
                                  lattice.RearFollowerState(45., 11., 5., 1., 1.5))
    prep = arms._Preparation(lattice.GRID[15], 1_000_000_000, 14.6, .25, 0.,
                             braking_ns=1_300_000_000, override_s=1.6)

    def bank(br, enabled=True):
        return revision_verifier.evaluate_owned_revision_bank(
            scene, prep, 1., (lattice.GRID[22],), leaf_path="", prior=.8, conditional_recovery=True,
            allow_yield_bank=enabled, front_stop_decel=br, side_clear_fn=lambda _: True)

    old, new = bank(None), bank(4.2)
    assert max(r.target.delta_v for r in bank(5.).evaluations) == 6.5
    assert max(r.target.delta_v for r in bank(4.2, False).evaluations) == 3.
    assert {r.target.delta_v for r in new.evaluations[len(old.evaluations):]} == {7.5, 8.}
    assert new.activate and new.best_eval.target.delta_v == 7.5
    for a, b in zip((old.keep_eval, *old.evaluations), (new.keep_eval, *new.evaluations)):
        assert (a.rear_margin, a.analytic_rear_gap, a.continuous_rear_gap, a.evidence_s) == (
            b.rear_margin, b.analytic_rear_gap, b.continuous_rear_gap, b.evidence_s)


@pytest.mark.parametrize("decel", [3.8, 4.2])
@pytest.mark.parametrize("obs", [
    _approach(), _approach(gap=15., y=-3.02, accel=0.), _approach(rears=(28., 31.)),
    _approach(y=4.4, accel=0.), _approach(gap=32., speed=13., accel=0.),
    _approach(gap=35., speed=17., accel=0.),
    _observation(_track("pedestrian", 22., 0.), rears=(26.,)),
])
def test_v5_forward_backward_and_native_parity(obs, decel):
    offsets = sorted({q.lateral for q in lattice.GRID_V3 if q.delta_v == 3.}, key=abs)
    grid = lattice.GRID_V3 + tuple(
        lattice.PreventiveContract(f"dv{dv:g}/y{lat:g}/yield", dv, lat, 1.)
        for dv in (4.5, 5.5, 6.5, 8.) for lat in offsets)
    scene = _scene(obs)
    options = dict(conditional_recovery=True, front_stop_decel=decel, allow_hidden_rolling=False)
    results = []
    for backend in ("python_reference", "c99_lattice_v1"):
        required = "1" if backend == "c99_lattice_v1" else "0"
        with patch.dict("os.environ", HC_REQUIRE_NATIVE_BACKEND=required), use_lattice_backend(backend):
            report = lattice.compare_backward_vs_forward(scene, grid, **options)
            report.assert_exact_parity()
            assert report.compared == 1 + (len(grid) - 1) * len(lattice.DELAYS)
            results.append(tuple(lattice.build_nested_delay_library(scene, grid, forward=forward, **options)
                                 for forward in (False, True)))
    assert results[0] == results[1]
    backward, forward = results[0]
    for b, f in zip(backward.evaluations, forward.evaluations, strict=True):
        assert (b.policy_id, b.status, b.reason) == (f.policy_id, f.status, f.reason)
        assert b.front_margin == pytest.approx(f.front_margin, abs=1.e-9)
        assert abs(b.utility - f.utility) < 1.e-9


def _ready_tree(tmp_path, *, action=None, support=None, **options):
    config = _tree_config(tmp_path, action, **asdict(_CONFIG), **options)
    if support is not None:
        config["leaf_support"]["leaves"][""].update(support)
    executor = arms.UnifiedContingencyExecutor.from_reset_config(config)
    executor.enable_v42_telemetry()
    for tick in range(30):
        executor._record_front(_observation(tick=tick))
    return executor


def _code(executor):
    return executor.last_v42_telemetry["v5_non_intervention_reason"]


def test_stop_envelope_requires_passage_even_at_full_braking():
    scene = _scene(_approach(gap=14., y=4., speed=13., accel=0.))
    grid = (lattice.GRID[0], lattice.GRID[22])
    lattice.compare_backward_vs_forward(scene, grid, front_stop_decel=4.2).assert_exact_parity()
    for verify in (lattice.evaluate_backward_library, lattice.evaluate_forward_library):
        full = verify(scene, grid)[1]
        row = verify(scene, grid, front_stop_decel=4.2)[1]
        assert row.status == lattice.Feasibility.PHYSICALLY_INFEASIBLE and row.reason == "front"
        assert row.front_margin == pytest.approx(full.front_margin) and row.front_margin < 0.


def test_stop_envelope_rejects_opposite_clear_sides_at_the_two_endpoints():
    # The full brake stops short of the crossing. The weak brake clears it
    # before entry. An intermediate brake stops in the pedestrian's path.
    scene = lattice.SceneGeometry(lattice.KinematicEnvelope(v0=16., rho=0.),
                                  lattice.CorridorObstacle(25., 26., 5.1, 5.3, v_y=-1.))
    grid = (lattice.GRID[0],)
    for decel in (4.2, 6.):
        endpoint = replace(scene, ego=replace(scene.ego, max_decel=decel))
        assert lattice.evaluate_backward_library(endpoint, grid)[0].front_margin > 0.
    backward, = lattice.evaluate_backward_library(scene, grid, front_stop_decel=4.2)
    forward, = lattice.evaluate_forward_library(scene, grid, front_stop_decel=4.2)
    assert backward.status == forward.status == lattice.Feasibility.PHYSICALLY_INFEASIBLE
    assert backward.front_margin == pytest.approx(forward.front_margin) and forward.front_margin < 0.
    assert all(not lo <= scene.ego.v0 <= hi for lo, hi in backward.speed_intervals)


def test_owned_stop_cannot_pass_hidden_crossing_on_weak_brake_alone(tmp_path):
    e = _ready_tree(tmp_path, enable_v5_hidden_physics=True, enable_v5_unified_initiation=True,
                    enable_v5_locus_latch=True)
    _step(e, _approach(gap=22.))
    prep = e.preparation
    assert prep.continuation_mode == "STOP" and e._front_stop_decel() == 3.8
    obs = _approach(31, 14., 5., speed=15.37)
    scene = _scene(obs)
    options = dict(conditional_recovery=True, front_stop_decel=3.8)
    assert lattice.committed_front_contact(scene, prep.contract, DT, prep.a0, prep.y0, prep.override_s,
                                           **options) is True
    assert revision_verifier.revised_front_contact(scene, prep, DT, **options) is True
    bank = revision_verifier.evaluate_owned_revision_bank(
        scene, prep, DT, (), leaf_path="", prior=.8, side_clear_fn=lambda _: True, **options)
    assert bank.keep_eval.status == lattice.Feasibility.PHYSICALLY_INFEASIBLE
    assert bank.keep_eval.reason == "front" and bank.keep_eval.front_margin < 0.
    _step(e, obs)
    assert not e._physical_checks["front_ok"]


def test_executable_stop_reserves_the_weaker_emergency_brake(tmp_path):
    e = _ready_tree(tmp_path, **dict.fromkeys(_V5_OFF, True))
    _step(e, _approach(30, 24., speed=13.))
    obs = _observation(_track("pedestrian", 23., 2.1, 1.), tick=31)
    scene = _scene(obs)
    bounded = Command(0., 0., .75)
    assert e._front_stop_decel() == 3.8
    assert e._executable_stop_clear(obs, scene, bounded, front_stop_decel=6.)
    assert not e._executable_stop_clear(obs, scene, bounded, front_stop_decel=3.8)
    assert _step(e, obs).u_selected.brake == 1.
    assert e.protective_handoff_mode != "BOUNDED_DECEL"


def test_executable_stop_cannot_clear_opposite_faces_or_truncate_a_slow_stop():
    coast = Command(0., 0., 0.)
    crossing = _observation(_track("pedestrian", 28., 6., 1.), speed_mps=16.)

    def clear(obs, brake, lower=None):
        config = replace(_CONFIG, ego_brake_mps2=brake)
        e = arms.UnifiedContingencyExecutor("HEGEL_TREE", config, enable_v5_locus_latch=True)
        scene = arms.observation_to_scene_geometry(obs, config, lane_verifier_version="actual_v1")
        return e._executable_stop_clear(obs, scene, coast, front_stop_decel=lower)

    # Either endpoint alone clears the crossing, on opposite sides.
    assert clear(crossing, 6.) and clear(crossing, 4.2)
    assert not clear(crossing, 6., 4.2)
    # At 36 m/s the weaker stop reaches this box after the full-brake
    # monitor horizon, even with its two seconds of extra lookahead.
    stationary = _observation(_track("pedestrian", 166.7, 0.), speed_mps=36.)
    assert clear(stationary, 6.) and not clear(stationary, 6., 4.2)


def test_handoff_and_monitor_reject_unsafe_bounded_decel(tmp_path):
    e = _ready_tree(tmp_path, **dict.fromkeys(_V5_OFF, True))
    # Zero initial acceleration activates the owner before the pedestrian appears.
    _step(e, _approach(30, 24., speed=13., accel=0.))
    assert e.machine.phase == ManeuverPhase.PREPARING and e._front_stop_decel() == 3.8
    receipt = _step(e, _observation(_track("pedestrian", 23., 2.1, 1.), tick=31))
    assert not e._physical_checks["front_ok"] and e.protective_handoff_mode != "BOUNDED_DECEL"
    assert receipt.u_selected.throttle == 0. and receipt.u_selected.brake == 1.
    assert e.monitor_record["unresolved_conflict"] and e.monitor_record["front_margin_m"] < 0.


@pytest.mark.parametrize("latch", [False, True])
def test_standalone_base_preserves_visible_emergency_prefix_until_ownership_or_hidden_veto(latch):
    options = dict(monitor_version="predictive_v1", lane_verifier_version="actual_v1")
    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", _CONFIG, enable_v5_hidden_physics=True,
                                       enable_v5_locus_latch=latch, **options)
    reactive = arms.UnifiedContingencyExecutor("B0_emg", _CONFIG, **options)
    for tick in range(3):
        obs = _observation(_track("pedestrian", 23. - .65*tick, 2.1 - .05*tick, 1.), tick=tick, rears=(25.,))
        if tick == 0:
            # On this same packet either an owned maneuver or a hidden veto
            # requires the longest stop, even without a live preparation in fallback.
            owned = arms._Preparation(lattice.GRID[22], 0, 13., 0., 0.)
            for prep, hidden in ((owned, False), (None, True)):
                command, record = e._shared_predictive_monitor(obs, _BASE, _BASE, _scene(obs), prep,
                                                               include_hidden=hidden)
                assert command.brake == 1. and record["front_margin_m"] < 0.
        with patch.object(e, "_executable_front_margins", wraps=e._executable_front_margins) as sweep:
            actual, expected = _step(e, obs), _step(reactive, obs)
        assert not e._locus_veto_latched and not sweep.called
        assert not e._v5_degraded_monitor_latched
        assert e.machine.phase == ManeuverPhase.BASE and e.preparation is None
        assert actual.u_selected == expected.u_selected and e.monitor_record == reactive.monitor_record
        assert actual.u_selected.brake == (.75 if tick == 0 else 1.)


@pytest.mark.parametrize("latch", [False, True])
def test_visible_crossing_retains_weak_braking_in_latched_or_cooldown_base(tmp_path, latch):
    e = _ready_tree(tmp_path, enable_v5_hidden_physics=True, enable_v5_locus_latch=latch,
                    enable_protective_handoff=True, enable_track_memory=True, enable_v5_unified_initiation=True)
    _step(e, _approach(30, 9., speed=7., accel=0.))
    assert e.machine.phase == ManeuverPhase.PREPARING
    phases = (ManeuverPhase.COMMITTED, ManeuverPhase.PHYSICAL_FALLBACK,
              ManeuverPhase.RECOVERING, ManeuverPhase.RECOVERING, ManeuverPhase.RECOVERING,
              ManeuverPhase.BASE, ManeuverPhase.BASE)
    with patch.object(e, "_executable_front_margins", wraps=e._executable_front_margins) as sweep:
        for i, phase in enumerate(phases):
            t = i * DT
            travel = 7. * t - .75 * t**2
            obs = _observation(_track("pedestrian", 8.4 - travel, 1.5 - t, 1.),
                               _track("occluder", 8.65 - travel, 2.4), tick=31 + i,
                               speed_mps=7. - 1.5 * t, accel_mps2=-1.5)
            sweep.reset_mock()
            receipt = _step(e, obs)
            assert e.machine.phase == phase and e.last_applied.gear == 0
            assert e._locus_veto_latched is (latch and i >= 1)
            assert e._handoff_rearm_required is (not latch and i >= 1)
            assert receipt.u_selected.brake == 1.
            if phase == ManeuverPhase.BASE:
                assert e.preparation is None and sweep.called
                assert sweep.call_args.kwargs["prep"] is None and not sweep.call_args.kwargs["include_hidden"]
                assert sweep.call_args.kwargs["front_stop_decel"] == 3.8


def test_standard_handoff_cooldown_monitors_visible_pedestrian_in_base(tmp_path):
    e = _ready_tree(tmp_path, action=_FIRM, **_V5_FULL)
    e._handoff_rearm_required = True
    coast = Command(0., 0., 0.)
    for tick in range(30, 39):
        obs = _approach(tick, 15. - .27 * (tick - 30), speed=5.4, accel=0.)
        receipt = _step(e, obs, base=coast)
        assert receipt.guard_state == "ACTIVE" and e._handoff_rearm_required
        assert not e.monitor_record["prefilter_triggered"] and receipt.u_selected == coast
    obs = _observation(_track("pedestrian", 5.5729, 2.1, 1.), _track("occluder", 12.57, 2.4),
                       tick=39, speed_mps=5.4)
    partial, full = e._executable_front_margins(
        obs, _scene(obs), (-4.5, -6.), *e._v42_delay_bounds(obs), horizon=3.,
        include_hidden=False, stop_only=True, front_stop_decel=3.8)
    assert partial == pytest.approx(-.051, abs=.001) and full == pytest.approx(.016, abs=.001)
    receipt = _step(e, obs, base=coast)
    assert e.machine.phase == ManeuverPhase.BASE and e.preparation is None
    assert e._handoff_rearm_required and not e._locus_veto_latched
    assert receipt.u_selected.brake == 1. and e.monitor_record["front_margin_m"] == pytest.approx(full)


def test_standard_fallback_keeps_degraded_monitor_on_support_exit(tmp_path):
    config = _tree_config(tmp_path, _FIRM, **asdict(_CONFIG), **_V5_FULL)
    worker = matrix._tree_worker()
    worker.handle(dict(cmd="reset", episode_id="support_exit", mode="contingency", config=config))
    e = worker.executor

    def step(obs):
        packet = make_step(obs.decision_ns, obs.ego, list(obs.visible_front_tracks),
                           list(obs.visible_rear_tracks), [], [], [])
        offer = worker.handle(packet)
        return worker.handle(dict(cmd="feedback", applied=offer["u_selected"]))

    for tick in range(30):
        step(_observation(tick=tick))
    for tick in range(30, 40):
        receipt = step(_approach(tick, 25. - .65 * (tick - 30), speed=13., accel=0.,
                                 rears=(.5,) if tick == 31 else ()))
        assert receipt["guard_state"] == "ACTIVE"
        if tick == 30:
            assert receipt["selected_contract_id"] == "dv3/y0/full"
        if tick == 31:
            assert receipt["phase"] == "PHYSICAL_FALLBACK"
            assert e._physical_checks["front_ok"] and not e._physical_checks["rear_ok"]
        if tick >= 35:
            assert receipt["phase"] == "BASE" and e._handoff_rearm_required
            assert not e.monitor_record["prefilter_triggered"] and receipt["u_selected"] == receipt["u_base"]

    # Leave 2 cm after coasting through the delay, full weak braking and the 10 cm buffer.
    gap = 13. * _CONFIG.ego_delay_s + 13.**2 / (2. * 3.8) + .1 + .02
    obs = _observation(_track("pedestrian", gap, 2.7, 1.), _track("occluder", 18.5, 2.4), tick=40)
    receipt = step(obs)
    assert receipt["guard_state"] == "INSUFFICIENT_SUPPORT" and receipt["command_guard_state"] == "OUT"
    assert receipt["phase"] == "BASE" and not e._handoff_rearm_required and not e._locus_veto_latched
    assert receipt["u_selected"]["brake"] == 1.
    assert e.monitor_record["front_margin_m"] == pytest.approx(.02)
    assert e._v5_degraded_monitor_latched and e._front_stop_decel() == 3.8
    for tick in range(41, 45):
        step(_observation(tick=tick))
        assert e._v5_degraded_monitor_latched is (tick < 44)


@pytest.mark.parametrize("gear,gap", [(0, 34.36), (1, 23.7)], ids=["gap_jump", "healthy_brake"])
def test_degraded_monitor_resets_without_locus_veto(tmp_path, gear, gap):
    e = _ready_tree(tmp_path, action=_FIRM, **dict(_V5_FULL, enable_v5_locus_latch=False))
    _step(e, _approach(30, 25., speed=13., accel=0.))
    _step(e, _approach(31, 24.35, speed=13., accel=0., rears=(.5,)), applied=Command(0., 0., .75, gear=gear))
    assert e.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK and e._v5_degraded_monitor_latched
    _step(e, _approach(32, gap, speed=13., accel=0.))
    assert not e._v5_degraded_monitor_latched


@pytest.mark.parametrize("gap,standalone", [(26.3, False), (26.15, False), (25.5, True)])
def test_weak_brake_monitor_reserves_full_stop_from_first_tick(tmp_path, gap, standalone):
    options = dict(enable_v5_hidden_physics=True) if standalone else dict.fromkeys(_V5_OFF, True)
    e = _ready_tree(tmp_path, **options)
    _step(e, _approach(30, 24., speed=13., accel=0.))
    assert e.machine.phase == ManeuverPhase.PREPARING and e._front_stop_decel() == 3.8
    obs = _observation(_track("pedestrian", gap, 2.7, 1.), tick=31)
    assert not e._executable_stop_clear(obs, _scene(obs), Command(0., 0., .75), front_stop_decel=3.8)
    receipt = _step(e, obs)
    assert receipt.u_selected.brake == 1. and receipt.u_selected.throttle == 0.
    # Coasting through the delay, then full weak braking, with 10 cm of padding.
    margin = gap - .1 - 13. * _CONFIG.ego_delay_s - 13.**2 / (2. * 3.8)
    assert e.monitor_record["front_margin_m"] == pytest.approx(margin)
    assert e.monitor_record["unresolved_conflict"] is (margin < 0.)


@pytest.mark.parametrize("observed", [-6., -3.8])
def test_weak_brake_scales_matching_fifos_and_held_partial_brake(observed):
    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", _CONFIG, enable_v5_hidden_physics=True,
                                       lane_verifier_version="actual_v1")
    full = Command(0., 0., 1.)
    for tick in range(6):
        _step(e, _observation(tick=tick, accel_mps2=observed), base=full)
    obs = _observation(_track("pedestrian", 30., 0.), tick=6, accel_mps2=observed)
    partial = Command(0., 0., .75)
    prep = arms._Preparation(lattice.GRID[22], 0, 13., 0., 0.)
    command, record = e._shared_predictive_monitor(obs, partial, partial, _scene(obs), prep)
    assert command == partial and not record["override_applied"]
    # All six in-flight ticks brake at 3.8, then the held command delivers 75% of that.
    delay = _CONFIG.ego_delay_s
    fast, _ = e._v42_delay_bounds(obs)
    schedule = e._front_delay_schedule(obs, fast, 3.8 / _CONFIG.ego_brake_mps2)
    assert sum(dt * a for dt, a in schedule) / delay == pytest.approx(-3.8)
    travel = 13. * delay - .5 * 3.8 * delay**2 + (13. - 3.8 * delay)**2 / (2. * .75 * 3.8)
    assert record["front_margin_m"] == pytest.approx(30. - .1 - travel)


@pytest.mark.parametrize("stop,brake,observed,rear", [(28.2, 1., 0., 60.), (28.4, .75, 0., 60.),
                                                     (24.5, .75, -3.8, 66.)])
def test_weak_brake_monitor_keeps_red_light_buffer(stop, brake, observed, rear):
    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", _CONFIG, enable_v5_hidden_physics=True,
                                       monitor_version="predictive_v1", lane_verifier_version="actual_v1")
    full = Command(0., 0., 1.)
    if observed:
        for tick in range(6):
            _step(e, _observation(tick=tick, accel_mps2=observed), base=full)
    # One tick at 75% before full braking needs 26.30 m from coast, less with braking in flight.
    obs = _observation(_track("pedestrian", 35., 0.), tick=6, accel_mps2=observed, rears=(rear,),
                       red_light_stop_dist_m=stop)
    prep = arms._Preparation(lattice.GRID[22], 0, 13., 0., 0.)
    command, _ = e._shared_predictive_monitor(obs, full, full, _scene(obs), prep)
    assert command.brake == brake


def test_standalone_hidden_veto_through_fallback_and_recovery(tmp_path):
    e = _ready_tree(tmp_path, enable_v5_hidden_physics=True)
    assert not e.enable_owned_revision and not e.enable_protective_handoff
    first = _approach(30, 24.27, speed=14.05, accel=-1.)
    proposed = _step(e, first).u_proposed
    assert e.machine.phase == ManeuverPhase.PREPARING and e.preparation.effective_lateral
    assert proposed.brake * 3.8 == pytest.approx(e.preparation.command(first, _BASE, _CONFIG).brake * 6.)
    with patch.object(e, "_shared_predictive_monitor", wraps=e._shared_predictive_monitor) as monitor:
        for tick in (31, 32, 33):
            # A follower vetoes holding the first ramp command after the preparation is gone.
            obs = _approach(tick, 23.57 - 14. * DT * (tick - 31), speed=14. - 3.8 * DT * (tick - 31),
                            accel=0., rears=(30.,) if tick > 31 else ())
            r = _step(e, obs)
            assert e._front_stop_decel() == pytest.approx(3.8)
            assert e.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK and e.preparation is None
            assert e._physical_checks["front_ok"] is (tick > 31)
            assert e._fallback_hidden_veto and monitor.call_args.kwargs["include_hidden"]
            monitor_prep = monitor.call_args.args[4]
            assert monitor_prep.effective_lateral == 0.
            if tick == 31:
                assert monitor_prep.lateral_dropped
            assert r.u_selected.brake == 1. and r.u_selected.throttle == 0.
            assert e.monitor_record["front_margin_m"] >= 0.
            if tick == 31:
                assert e.monitor_record["front_margin_m"] == pytest.approx(1.051778)
        _step(e, _observation(tick=34))
        assert e.machine.phase == ManeuverPhase.RECOVERING
        assert not e._fallback_hidden_veto and not monitor.call_args.kwargs["include_hidden"]


@pytest.mark.parametrize("options", [dict(enable_v5_hidden_physics=True), _V5_FULL])
def test_healthy_front_veto_and_recovery_match_v42_without_hidden_braking(tmp_path, options):
    reference, current = (_ready_tree(tmp_path, **opts) for opts in (_V42, options))
    base = replace(_BASE, gear=1)
    reference.last_applied = current.last_applied = base
    sequence = [_approach(30, 16., speed=13.05, accel=-1.), _approach(31, 15., speed=13., accel=0.)]
    sequence.extend(_approach(31 + i, 15. - .65*i, speed=13. - .3*i, accel=0., rears=(30.,))
                    for i in (1, 2))
    sequence.extend((_observation(tick=34), _observation(tick=35), _approach(36, y=3.2, accel=0.)))
    with patch.object(current, "_shared_predictive_monitor", wraps=current._shared_predictive_monitor) as monitor:
        for tick, obs in enumerate(sequence, 30):
            before, after = (_step(e, obs, base=base) for e in (reference, current))
            assert current._front_stop_decel() is None and not current._fallback_hidden_veto
            assert not current._locus_veto_latched and not monitor.call_args.kwargs["include_hidden"]
            assert current.machine.phase == reference.machine.phase
            assert replace(after, trace_digest=before.trace_digest) == before
            if tick == 31:
                assert current.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK
                assert not current._physical_checks["front_ok"] and after.u_selected == base
    assert current.continuation_mode == "CONTINUE_CLEAR"


def test_standalone_nominal_brake_monitors_hidden_crossing_without_preparation(tmp_path):
    e = _ready_tree(tmp_path, enable_v5_hidden_physics=True)
    e.last_applied = replace(e.last_applied, gear=1)
    assert e._front_stop_decel() is None
    obs = _approach(31, 12.3, speed=13., accel=0.)
    base = replace(_BASE, gear=1)
    command, record = e._shared_predictive_monitor(obs, base, base, _scene(obs), include_hidden=True)
    assert command.brake == 1. and command.throttle == 0.
    assert record["front_margin_m"] >= 0.


@pytest.mark.parametrize("gap,stop_clear", [(20.1, False), (20.45, True)])
def test_standalone_rear_veto_cannot_replace_safe_preparation_with_unsafe_throttle(tmp_path, gap, stop_clear):
    e = _ready_tree(tmp_path, enable_v5_hidden_physics=True)
    _step(e, _approach(30, 20.5, speed=13.05, accel=-1.))
    obs = _approach(31, gap, speed=13., accel=0., rears=(.5,))
    assert e._executable_stop_clear(obs, _scene(obs), _BASE, front_stop_decel=e._front_stop_decel()) == stop_clear
    r = _step(e, obs)
    assert e.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK
    assert e._physical_checks["front_ok"] and not e._physical_checks["rear_ok"]
    assert r.u_selected.brake == 1. and r.u_selected.throttle == 0.


def test_coasting_fallback_after_rear_veto_still_checks_hidden_crossing(tmp_path):
    e = _ready_tree(tmp_path, enable_v5_hidden_physics=True)
    e.machine.phase = ManeuverPhase.COMMITTED
    q = next(q for q in e.grid if q.contract_id == "dv2/y0/early")
    e.preparation = arms._Preparation(q, 0, 15., .61, 0., override_s=1.8)
    obs = _approach(30, 20.7, 3.2, speed=13., accel=0., rears=(.5,))
    with patch.object(e, "_shared_predictive_monitor", wraps=e._shared_predictive_monitor) as monitor:
        receipt = _step(e, obs, base=Command(0., 0., 0.))
    assert e.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK
    assert e._physical_checks["front_ok"] and not e._physical_checks["rear_ok"]
    assert not e._fallback_hidden_veto and monitor.call_args.kwargs["include_hidden"]
    assert monitor.call_args.args[2] == Command(0., 0., 0.)
    assert receipt.u_selected.brake == 1.


def _coasting_tree(tmp_path, action, options, **ego):
    # Fill both actuator queues as well as the front history before initiation.
    config = _tree_config(tmp_path, action, **asdict(_CONFIG), **options)
    e = arms.UnifiedContingencyExecutor.from_reset_config(config)
    for tick in range(30):
        _step(e, _observation(tick=tick, **ego), base=Command(0., 0., 0.))
    return e


def _stale_rear(obs):
    return replace(obs, packets=tuple(replace(p, capture_ns=p.capture_ns - 10_000_000)
                                      if p.sensor == "rear" else p for p in obs.packets))


@pytest.mark.parametrize("stale", [True, False], ids=["stale_rear", "follower"])
def test_extended_first_tick_side_veto_keeps_hidden_stop_through_fallback(tmp_path, stale):
    e = _coasting_tree(tmp_path, dict(_FIRM, duration="EARLY"), _V5_FULL,
                       speed_mps=16., speed_limit_mps=16., lateral_offset_m=-.1)
    base = Command(0., .005, 0.)  # Correct the offset toward the blocked side.
    with patch.object(e, "_shared_predictive_monitor", wraps=e._shared_predictive_monitor) as monitor:
        for tick, gap in ((30, 33.2), (31, 32.4)):
            obs = _approach(tick, gap, 3.85, 16., 0., lateral_offset_m=-.1, speed_limit_mps=16.,
                            blocked=True, rears=(12.,) if tick == 31 and not stale else ())
            if tick == 31 and stale:
                obs = _stale_rear(obs)
            receipt = _step(e, obs, base=base)
            assert e.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK and e.preparation is None
            if tick == 30:
                assert e._wait_decision.contract_id == "dv8/y0/yield"
                assert e._physical_checks["front_ok"] and not e._physical_checks["side_ok"]
            assert not e._locus_veto_latched and not e._fallback_hidden_veto
            assert monitor.call_args.kwargs["include_hidden"] and receipt.u_selected.brake == 1.
    assert e._v5_extended_fallback and e.monitor_record["front_margin_m"] == pytest.approx(.499)
    _step(e, _observation(tick=32))
    assert e.machine.phase == ManeuverPhase.RECOVERING and e._v5_extended_fallback


def test_extended_fallback_reentry_after_one_recovery_tick(tmp_path):
    e = _coasting_tree(tmp_path, dict(_FIRM, duration="EARLY"), _V5_FULL,
                       speed_mps=16., speed_limit_mps=16.)
    coast = Command(0., 0., 0.)

    def step(tick, gap, *, stale=False):
        obs = _approach(tick, gap, 3.85, 16., 0., speed_limit_mps=16.)
        return _step(e, _stale_rear(obs) if stale else obs, base=coast)

    step(30, 34.4)
    assert e.selected_contract_id == "dv8/y0/yield"
    step(31, 33.6, stale=True)
    assert e.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK
    step(32, 32.8)
    assert e.machine.phase == ManeuverPhase.RECOVERING and e._v5_extended_fallback
    with patch.object(e, "_shared_predictive_monitor", wraps=e._shared_predictive_monitor) as monitor:
        receipt = step(33, 32., stale=True)
    assert e.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK and e._v5_extended_fallback
    assert monitor.call_args.kwargs["include_hidden"] and monitor.call_args.kwargs["degraded_hidden"]
    assert receipt.u_selected.brake == 1. and e.monitor_record["front_margin_m"] == pytest.approx(.099)
    for tick in range(34, 38):
        _step(e, _observation(tick=tick), base=coast)
    assert e.machine.phase == ManeuverPhase.BASE and not e._v5_extended_fallback


def test_extended_fallback_survives_one_healthy_gear_tick(tmp_path):
    e = _coasting_tree(tmp_path, dict(_FIRM, duration="EARLY"), _V5_FULL,
                       speed_mps=16., speed_limit_mps=16., lateral_offset_m=-.1)
    with patch.object(e, "_shared_predictive_monitor", wraps=e._shared_predictive_monitor) as monitor:
        for tick, gap in ((30, 34.), (31, 33.2), (32, 32.4)):
            obs = _approach(tick, gap, 3.85, 16., 0., lateral_offset_m=-.1, speed_limit_mps=16., blocked=True)
            base = Command(0., .005, 0., gear=e.last_applied.gear)
            receipt = e.evaluate(obs if tick == 30 else _stale_rear(obs), base)
            assert e.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK and e._v5_extended_fallback
            if tick == 30:
                assert e._wait_decision.contract_id == "dv8/y0/yield" and not e._physical_checks["side_ok"]
            assert monitor.call_args.kwargs["degraded_hidden"] is (tick != 31)
            # Applied feedback determines the gear seen at the next tick.
            e.advance(replace(receipt.u_selected, gear=int(tick == 30)))
    assert monitor.call_args.kwargs["include_hidden"] and receipt.u_selected.brake == 1.
    assert e.monitor_record["front_margin_m"] == pytest.approx(.499)


@pytest.mark.parametrize("visible", [None, "pedestrian", "occluder"])
def test_standard_braking_fallback_uses_nominal_hidden_and_weak_visible_stops(tmp_path, visible):
    obs = _approach(31, 24.35, speed=13.01, accel=.2, rears=(12.,))
    if visible:
        # A pedestrian reveals the crossing. A second solid keeps both sweeps active.
        obs = replace(obs, visible_front_tracks=(*obs.visible_front_tracks, _track(visible, 26.51, 0.)))

    def run(options):
        e = _coasting_tree(tmp_path, _FIRM, options)
        _step(e, _approach(30, 25., speed=13., accel=0.))
        assert e.selected_contract_id == "dv3/y0/full"
        receipt = _step(e, obs, base=Command(0., 0., .1))
        assert e.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK and not e._physical_checks["rear_ok"]
        assert not e._v5_extended_fallback and not e._fallback_hidden_veto
        return receipt.u_selected, e.monitor_record

    command, record = run(_V5_FULL)
    if visible:
        # Full 3.8 m/s² braking after the delay clears the visible actor by only 2 cm.
        assert command.brake == 1. and record["front_margin_m"] == pytest.approx(.021, abs=.001)
    else:
        assert (command, record) == run(_V42)
        assert command.brake == .5 and record["rear_margin_m"] == pytest.approx(1.460, abs=.001)
        assert not record["unresolved_conflict"]


@pytest.mark.parametrize("gear,gap,stop_clear", [(0, 20.6, False), (1, 12.3, False),
                                                (0, 20.7, True), (1, 14., True)])
@pytest.mark.parametrize("contract", ["dv2/y0/early", "dv2/y0.15/early"])
def test_standalone_due_stop_checks_executable_hidden_clearance(gear, gap, stop_clear, contract):
    e = arms.UnifiedContingencyExecutor(
        "HEGEL_TREE", _CONFIG, enable_v5_hidden_physics=True, library_version="v3",
        monitor_version="predictive_v1", lane_verifier_version="actual_v1")
    e.enable_v42_telemetry()
    e.last_applied = replace(e.last_applied, gear=gear)
    e.machine.phase = ManeuverPhase.COMMITTED
    q = next(q for q in lattice.GRID_V3 if q.contract_id == contract)
    e.preparation = arms._Preparation(q, 0, 15., .61, 0., override_s=1.8)
    obs = _approach(30, gap, 3.2, speed=13., accel=0.)
    # The anchored suffix clears. Even where a stop after one tick clears, holding throttle does not.
    assert e.preparation.stop_due(obs, e.config) and e._front_solid_check(obs, _scene(obs), e.preparation)
    r = _step(e, obs, base=replace(_BASE, gear=gear))
    assert r.u_proposed.throttle > 0.
    # The nominal straight STOP retains its existing executable check, without a hidden monitor override.
    front_ok = stop_clear or (gear == 1 and q.lateral != 0.)
    assert e._physical_checks["front_ok"] == front_ok
    assert e.machine.phase == (ManeuverPhase.COMMITTED if front_ok else ManeuverPhase.PHYSICAL_FALLBACK)
    if gear == 1:
        assert not e._fallback_hidden_veto and not e.emergency_active
        assert r.u_selected == (r.u_proposed if front_ok else r.u_base)
        return
    assert e._fallback_hidden_veto is (not stop_clear)
    assert r.u_selected.brake == 1. and r.u_selected.throttle == 0.
    assert e.monitor_record["front_margin_m"] >= 0.


@pytest.mark.parametrize("gear,gap", [(0, 20.6), (0, 20.7), (1, 12.3), (1, 14.)])
@pytest.mark.parametrize("contract", ["dv2/y0/early", "dv2/y0.15/early"])
def test_owned_standard_due_stop_preserves_v42_throttle(gear, gap, contract):
    base = replace(_BASE, gear=gear)
    obs = _approach(30, gap, 3.2, speed=13., accel=0.)
    q = next(q for q in lattice.GRID_V3 if q.contract_id == contract)
    prep = arms._Preparation(q, 0, 15., .61, 0., override_s=1.8)
    assert prep.stop_due(obs, _CONFIG)
    receipts = []
    for options in (_V42, _V5_FULL):
        e = arms.UnifiedContingencyExecutor("HEGEL_TREE", _CONFIG, library_version="v3",
                                           monitor_version="predictive_v1", lane_verifier_version="actual_v1", **options)
        e.last_applied = base
        e.machine.phase, e.preparation = ManeuverPhase.COMMITTED, prep
        with patch.object(e, "_shared_predictive_monitor", wraps=e._shared_predictive_monitor) as monitor:
            receipts.append(_step(e, obs, base=base))
        assert not monitor.call_args.kwargs["include_hidden"] and not e.emergency_active
        assert e.machine.phase == ManeuverPhase.COMMITTED and e._physical_checks["front_ok"]
        assert receipts[-1].u_selected.throttle > 0. and e.protective_handoff_mode is None
    before, after = receipts
    assert replace(after, trace_digest=before.trace_digest) == before


@pytest.mark.parametrize("latch,geometry", [(True, {}), (True, dict(speed_limit_mps=15.)), (False, {})])
def test_hidden_veto_survives_sustained_physical_fallback(tmp_path, latch, geometry):
    options = dict.fromkeys(_V5_OFF, True) if latch else dict(
        enable_protective_handoff=True, enable_v5_hidden_physics=True, enable_v5_unified_initiation=True)
    e = _ready_tree(tmp_path, **options)
    _step(e, _approach(30, 17.55, speed=13., accel=0., **geometry))
    assert e.machine.phase == ManeuverPhase.PREPARING
    with patch.object(e, "_offer", wraps=e._offer) as offer, patch.object(
            e, "_shared_predictive_monitor", wraps=e._shared_predictive_monitor) as monitor:
        for tick, gap in ((31, 16.90), (32, 16.25), (33, 15.60)):
            obs = _approach(tick, gap, speed=13., accel=0., rears=(30.,), **geometry)
            receipt = _step(e, obs)
            assert e.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK and e.preparation is None
            assert e._physical_checks["front_ok"] is (tick > 31)
            assert e._locus_veto_latched is latch
            assert offer.call_args.args[-1]["v5_fallback_hidden_veto"] is True
            assert monitor.call_args.kwargs["include_hidden"]
            assert receipt.u_selected.brake == 1. and receipt.u_selected.throttle == 0.
        _step(e, _observation(tick=34))
    assert e.machine.phase == ManeuverPhase.RECOVERING
    assert offer.call_args.args[-1]["v5_fallback_hidden_veto"] is False


def test_hidden_front_veto_blocks_base_throttle_without_locus_latch(tmp_path):
    e = _ready_tree(tmp_path, enable_protective_handoff=True, enable_v5_hidden_physics=True,
                    enable_v5_unified_initiation=True, enable_v5_locus_latch=False)
    _step(e, _approach(gap=22.))
    with patch.object(e, "_shared_predictive_monitor", wraps=e._shared_predictive_monitor) as monitor:
        # The lane offset prevents a protective handoff after the front veto.
        receipt = _step(e, _approach(31, 14., 5., speed=15.37, lateral_offset_m=.85))
    assert e.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK and not e._physical_checks["front_ok"]
    assert monitor.call_args.kwargs["include_hidden"]
    assert receipt.u_selected.throttle == 0. and receipt.u_selected.brake == 1.


@pytest.mark.parametrize("latch", [False, True])
def test_unrevised_hidden_veto_keeps_monitor_coverage_when_handoff_fails(tmp_path, latch):
    e = _ready_tree(tmp_path, enable_protective_handoff=True, enable_v5_locus_latch=latch)
    _step(e, _approach(30, 25., speed=13., accel=0.))
    assert e.preparation.revision is None and e.preparation.continuation_mode == "STOP"
    obs = _approach(31, 15., speed=13., accel=0., lateral_offset_m=.85)
    assert not lattice.recovery_lane_ok(_scene(obs).ego)
    base = Command(.72, 0., 0.)
    with patch.object(e, "_shared_predictive_monitor", wraps=e._shared_predictive_monitor) as monitor:
        receipt = e.evaluate(obs, base)
    assert e.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK and not e._physical_checks["front_ok"]
    assert monitor.call_args.kwargs["include_hidden"] is latch
    assert receipt.u_selected == (Command(0., 0., 1.) if latch else base)
    if latch:
        # With hidden physics off, only the locus latch carries the veto forward.
        e.advance(receipt.u_selected)
        receipt = _step(e, _approach(32, 14.35, speed=13., accel=0., lateral_offset_m=.85, rears=(30.,)))
        assert e.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK and e._physical_checks["front_ok"]
        assert receipt.u_selected.brake == 1.


@pytest.mark.parametrize("wait_mode", ["full_wait", "masked_wait", "policy_wait"])
def test_unified_initiation_retains_standard_delayed_policies(tmp_path, wait_mode):
    full = wait_mode == "full_wait"
    action = _FIRM if full else dict(_FIRM, lat="AWAY")
    e = _ready_tree(tmp_path, action=action, wait_mode=wait_mode, enable_v5_unified_initiation=True)
    obs = _approach(gap=12. if full else 17., y=3.6, speed=13., accel=-2.5 if full else 0.)
    _step(e, obs)
    decision = e._wait_decision
    assert decision.contract_id.endswith("/yield")
    assert decision.best_wait_policy_id == "dv0/y-0.4/full@0.25"
    assert not decision.best_wait_allowed_by_leaf
    if not full:
        # The AWAY leaf can wait for a standard firm shift even though
        # the best unrestricted wait is outside its authority.
        assert decision.u_imm < decision.executable_wait_utility < decision.full_wait_utility
        assert decision.executable_wait_utility == decision.masked_wait_utility
    assert (e.trigger_status, e.trigger_reason) == ("DEFER", "delayed_option_superior")
    assert not e.trigger_activate and e.preparation is None


def test_front_veto_latches_on_committed_bounded_hold_before_recovery(tmp_path):
    e = _ready_tree(tmp_path, enable_v5_locus_latch=True)
    _step(e, _approach())
    _step(e, _approach(31, 20.23, speed=15.37))
    assert not e._locus_veto_latched
    _step(e, _approach(32, 15., speed=15.24))
    assert not e._physical_checks["front_ok"] and e.protective_handoff_mode == "BOUNDED_DECEL"
    assert e.machine.phase == ManeuverPhase.COMMITTED and e._locus_veto_latched
    for tick in range(33, 44):
        obs = _observation(tick=tick) if tick == 33 else _approach(tick, 21., 3.2, accel=0.)
        _step(e, obs)
        assert e.machine.phase == (ManeuverPhase.RECOVERING if tick < 36 else ManeuverPhase.BASE)
        assert e._locus_veto_latched and e.preparation is None
        if tick > 36:
            assert e._wait_decision.activate
            assert e._immediate[e._wait_decision.contract_id].continuation_mode == "CONTINUE_CLEAR"
            assert not e.trigger_activate and e.trigger_reason == "locus_latched"


def test_weaker_front_brake_cannot_extend_legacy_lateral_completion_time():
    obs = _approach(30, 5.75, -2.4, speed=7., accel=0.)
    scene = arms.observation_to_scene_geometry(obs, _CONFIG, lane_verifier_version="legacy",
                                                rear_mode="candidate_conditioned")
    q = next(q for q in lattice.GRID if q.contract_id == "dv3/y0.4/full")
    for verify in (lattice.evaluate_backward_library, lattice.evaluate_forward_library):
        for decel in (None, 4.2):
            row = verify(scene, (lattice.GRID[0], q), front_stop_decel=decel)[1]
            assert row.status == lattice.Feasibility.PHYSICALLY_INFEASIBLE and row.reason == "dynamics"
            assert row.front_margin > 0.
    prep = arms._Preparation(q, 0, 7., 0., 0.)
    bank = revision_verifier.evaluate_owned_revision_bank(
        scene, prep, 0., (), leaf_path="", prior=.8, side_clear_fn=lambda _: True, front_stop_decel=4.2)
    assert bank.keep_eval.status == lattice.Feasibility.PHYSICALLY_INFEASIBLE
    assert bank.keep_eval.reason == "road"


@pytest.mark.parametrize("veto", ["front", "rear"])
def test_standalone_veto_survives_support_exit_and_only_positive_stop_rearms(tmp_path, veto):
    # A calibrated radius admits both approach states but excludes the low-speed sample.
    support = dict(dimensions=["stop_margin_mm"], center=[0.], covariance=[[4000.**2]])
    e = _ready_tree(tmp_path, support=support, enable_owned_revision=False,
                    enable_protective_handoff=True, enable_v5_locus_latch=True)
    _step(e, _approach(30, 25., speed=13., accel=0.))
    assert e.machine.phase == ManeuverPhase.PREPARING and e.preparation.revision is None
    receipt = _step(e, _approach(31, 16. if veto == "front" else 25., speed=13., accel=0.,
                                 rears=() if veto == "front" else (.5,)))
    assert not e.revision_applied and e._locus_veto_latched
    assert e.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK
    if veto == "front":
        assert e.protective_handoff_mode == "SHARED_MONITOR"
        assert receipt.arbitration_reason == "visible_emergency"
        assert receipt.u_selected.brake > 0.
    else:
        assert _code(e) == "REAR_VETO"
    for tick in range(32, 38):
        if tick in (32, 36):
            receipt = _step(e, _approach(tick, 26., speed=7., accel=0.))
            assert e.route_status == "UNSUPPORTED_LEAF_PASS" and receipt.guard_state == "OUT"
        else:
            _step(e, _approach(tick, 21., 3.2, accel=0.))
        assert e._locus_veto_latched and e.preparation is None
    # The raw trigger would initiate a rolling continuation on this same locus.
    assert e._wait_decision.activate and e.machine.phase == ManeuverPhase.BASE
    assert e._immediate[e._wait_decision.contract_id].continuation_mode == "CONTINUE_CLEAR"
    assert (e.trigger_activate, e.trigger_status, e.trigger_reason) == (False, "PASS", "locus_latched")
    assert _code(e) == "LOCUS_LATCHED"
    _step(e, _approach(38, 25., speed=13., accel=0.))
    assert not e._locus_veto_latched and _code(e) == "ACTIVATE"
    assert e.preparation.continuation_mode == "STOP" and e._immediate[e.selected_contract_id].front_margin > 0.


@pytest.mark.parametrize("options", [
    dict(_V42, enable_track_memory=True, enable_v5_locus_latch=True), _V5_FULL,
], ids=["V5_mem_latch", "V5_full"])
@pytest.mark.parametrize("extended", [False, True])
def test_owned_fallback_preserves_standard_rearm_and_latches_extended_yields(tmp_path, options, extended):
    e = _ready_tree(tmp_path, **options)
    e.machine.phase = ManeuverPhase.COMMITTED
    e.owner_leaf = e.tree.ownership.update("COMMITTED", "")
    if extended:
        q = lattice.PreventiveContract("dv6.5/y0/yield", 6.5, 0., 1.)
        revision = None
    else:
        q = next(q for q in e.grid if q.contract_id == "dv2/y0/full")
        revision = revision_verifier.RevisionOverlay(250_000_000, 2.25, 1., 0., "dv3/y0/full", "",
                                                     override_s=1.5)
        e.owner_leaf = e.tree.ownership.revise("", max_revisions=1)
    e.preparation = arms._Preparation(q, 0, 13., 0., 0., override_s=1.45, revision=revision)
    _step(e, _approach(30, 25., speed=13., accel=0., rears=(.5,)))
    assert e.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK
    assert e._locus_veto_latched is extended
    assert e._v5_degraded_monitor_latched is e.enable_v5_hidden_physics
    assert e._handoff_rearm_required is not extended
    if extended:
        return

    # The same occluder still admits a positive STOP. Only the V4.2 guard blocks a restart.
    for tick in range(31, 38):
        receipt = _step(e, _approach(tick, 25., speed=13., accel=0.))
        assert receipt.guard_state == "ACTIVE" and e.preparation is None
        assert e._handoff_rearm_required and not e._locus_veto_latched
        if tick >= 35:
            assert e.machine.phase == ManeuverPhase.BASE and e._wait_decision.activate
            assert e._immediate[e._wait_decision.contract_id].continuation_mode == "STOP"
            assert not e.trigger_activate and e.trigger_reason == "handoff_cooldown"
    _step(e, _observation(tick=38))
    assert not e._handoff_rearm_required
    _step(e, _approach(39, 25., speed=13., accel=0.))
    assert e.machine.phase == ManeuverPhase.PREPARING


def test_unrevised_standard_fallback_blocks_same_occluder_restart(tmp_path):
    e = _ready_tree(tmp_path, action=_FIRM, **_V5_FULL)
    for tick in range(30, 39):
        obs = _approach(tick, 25. - .65 * (tick - 30), speed=13., accel=0., rears=(.5,) if tick == 31 else ())
        # Coast through recovery so the tick-39 stop is reachable without a hidden brake at tick 31.
        receipt = _step(e, obs, base=Command(0., 0., 0.) if 32 <= tick < 35 else _BASE)
        assert receipt.guard_state == "ACTIVE" and not e._locus_veto_latched
        if tick == 30:
            assert e.machine.phase == ManeuverPhase.PREPARING and e.selected_contract_id == "dv3/y0/full"
            assert e.preparation.revision is None and not e.preparation.lateral_dropped
            continue
        assert e._handoff_rearm_required and e.preparation is None
        if tick == 31:
            assert e.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK and not e.revision_applied
            assert e._physical_checks["front_ok"] and not e._physical_checks["rear_ok"]
            assert not e._fallback_hidden_veto and receipt.u_selected == _BASE
        if tick >= 35:
            assert e.machine.phase == ManeuverPhase.BASE and not e.trigger_activate
        if tick == 36:
            # The same packet on a fresh approach would initiate an extended yield.
            fresh = _ready_tree(tmp_path, action=_FIRM, **_V5_FULL)
            for prior_tick in range(30, tick):
                fresh._record_front(_observation(tick=prior_tick))
            _step(fresh, obs)
            assert fresh.selected_contract_id == "dv8/y0/yield"
            assert "dv8/y0/yield" not in e._immediate
    obs = _observation(_track("pedestrian", 28.4, 2.1, 1.), _track("occluder", 19.15, 2.4), tick=39)
    receipt = _step(e, obs)
    assert e._handoff_rearm_required and e.machine.phase == ManeuverPhase.BASE
    assert receipt.u_selected.brake == 1. and e.monitor_record["front_margin_m"] > 0.


@pytest.mark.parametrize("y,degraded_margin", [(3.85, -1.669), (2.4, .117)])
def test_extended_veto_requires_degraded_standard_stop_to_clear_latch(tmp_path, y, degraded_margin):
    e = _ready_tree(tmp_path, action=_FIRM, **_V5_FULL)
    for tick in range(30, 36):
        _step(e, _approach(tick, 28. - .65 * (tick - 30), 3.85, speed=15., accel=0.,
                           rears=(.5,) if tick == 31 else ()))
        if tick == 30:
            assert e.selected_contract_id == "dv8/y0/yield"
        if tick == 31:
            assert e.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK
    assert e.machine.phase == ManeuverPhase.BASE and e._locus_veto_latched
    obs = _approach(36, 24.0125, y, speed=12.5, accel=0.)
    degraded = e._verified_library(obs, _scene(obs), front_stop_decel=3.8)
    row = next(r for r in degraded.evaluations if r.delay_s == 0. and r.contract_id == "dv3/y0/full")
    assert row.front_margin == pytest.approx(degraded_margin, abs=.001)
    _step(e, obs)
    assert e._wait_decision.activate and e._wait_decision.contract_id == row.contract_id
    nominal = e._immediate[row.contract_id]
    assert nominal.status == lattice.Feasibility.FEASIBLE and nominal.continuation_mode == "STOP"
    if degraded_margin < 0.:
        assert nominal.front_margin == pytest.approx(3.589, abs=.001)
        assert e._locus_veto_latched and e.trigger_reason == "locus_latched"
        assert e.machine.phase == ManeuverPhase.BASE and e.preparation is None
    else:
        assert not e._locus_veto_latched and e.selected_contract_id == row.contract_id
        assert e.machine.phase == ManeuverPhase.PREPARING


def test_latch_clears_on_fourth_absent_tick_or_strictly_downstream_occluder():
    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", enable_v5_locus_latch=True)
    assert e.enable_protective_handoff
    _step(e, _approach(0, 15.))
    e._locus_veto_latched = True
    for tick in range(1, 5):
        _step(e, _observation(tick=tick))
        assert e._locus_absent_ticks == tick
        assert e._locus_veto_latched == (tick < 4)
    assert e._last_occluder_gap is None
    _step(e, _approach(5, 15.))
    e._locus_veto_latched = True
    _step(e, _approach(6, 25.))
    assert e._locus_veto_latched and e._locus_absent_ticks == 0
    _step(e, _approach(7, 35.01))
    assert not e._locus_veto_latched and e._last_occluder_gap == 35.01


@pytest.mark.parametrize("dv", [2., 3., 4.5, 6.5])
def test_only_extended_unrevised_owned_stops_reach_bounded_hold(dv):
    e = arms.UnifiedContingencyExecutor(
        "HEGEL_TREE", _CONFIG, library_version="v3", monitor_version="predictive_v1",
        lane_verifier_version="actual_v1", **_V5_FULL)
    e.machine.phase = ManeuverPhase.COMMITTED
    q = (next(q for q in e.grid if q.contract_id == f"dv{dv:g}/y0/full") if dv <= 3.
         else lattice.PreventiveContract(f"dv{dv:g}/y0/yield", dv, 0., 1.))
    e.preparation = arms._Preparation(q, 0, 13., 0., 0., override_s=1.45)
    obs = _approach(25, 4.640625, speed=12., accel=-1.5)
    assert e.preparation.stop_due(obs, e.config)
    assert e._handoff_eligible(e.preparation, front_ok=True, rear_ok=False) is (dv > 3.)
    r = e.evaluate(obs, Command(0., 0., 0.))
    assert not e._physical_checks["front_ok"]
    if dv <= 3.:
        assert e.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK and e.preparation is None
        assert e.protective_handoff_mode == "PHYSICAL_FALLBACK" and not e._locus_veto_latched
        assert not e._fallback_hidden_veto and not e.monitor_record["prefilter_triggered"]
        assert r.arbitration_reason == "physical_veto" and r.u_selected == r.u_base
    else:
        assert e.machine.phase == ManeuverPhase.COMMITTED and e.preparation.revision is None
        assert e.protective_handoff_mode == "BOUNDED_DECEL" and e._locus_veto_latched
        assert r.arbitration_reason == "protective_handoff_bounded_decel"
        assert r.u_selected.brake == 1.


@pytest.mark.parametrize("above_floor,brake", [(1.86, 1.), (1.33, 1.), (1.24, 2. / 3.8), (1.14, 0.)])
def test_bounded_decel_uses_one_tick_taper_only_with_brake_gain(above_floor, brake):
    floor, queued_dv = 8.16, -1.14
    q = lattice.PreventiveContract("dv8/y0/yield", 8., 0., 1.)
    prep = arms._Preparation(q, 0, floor + q.delta_v, 0., 0., protective_decel_mps2=-5.,
                             speed_floor_mps=floor)
    obs = _observation(speed_mps=floor + above_floor)
    speed = obs.ego["speed_mps"] + queued_dv
    command = prep.command(obs, _BASE, _CONFIG, queued_dv=queued_dv, brake_gain=3.8)
    assert command.throttle == 0. and command.brake == pytest.approx(brake)
    assert speed - DT * 3.8 * command.brake >= floor
    legacy = prep.command(obs, _BASE, _CONFIG, queued_dv=queued_dv)
    assert legacy.throttle == 0. and legacy.brake == (speed - floor) / .25 / _CONFIG.ego_brake_mps2


def test_weak_brake_bounded_handoff_and_hold_taper_in_physical_units():
    e = arms.UnifiedContingencyExecutor(
        "HEGEL_TREE", _CONFIG, library_version="v3", monitor_version="predictive_v1",
        lane_verifier_version="actual_v1", enable_v5_locus_latch=True, enable_v5_hidden_physics=True)
    e.machine.phase = ManeuverPhase.COMMITTED
    e.preparation = arms._Preparation(lattice.GRID[16], 0, 13., 0., 0., override_s=1.45)
    coast = Command(0., 0., 0.)
    first = _step(e, _approach(25, 12., speed=12., accel=-1.5), base=coast)
    assert first.arbitration_reason == "protective_handoff_bounded_decel"
    assert e.preparation.speed_floor_mps == 11.
    # The initial queue leaves 0.55 m/s to shed. Each full tick consumes 0.19 m/s.
    assert first.u_selected.brake == 1.
    second = _step(e, _approach(26, 11.4, speed=11.925, accel=-1.5), base=coast)
    assert e.protective_handoff_mode == "BOUNDED_DECEL" and e._physical_checks["front_ok"]
    assert second.u_selected.brake == 1.
    third = _step(e, _approach(27, 10.8, speed=11.85, accel=-1.5), base=coast)
    assert third.u_selected.brake == pytest.approx(.17 / DT / 3.8)


def _extended_bounded_decel():
    e = arms.UnifiedContingencyExecutor(
        "HEGEL_TREE", _CONFIG, library_version="v3", monitor_version="predictive_v1",
        lane_verifier_version="actual_v1", **_V5_FULL)
    q = lattice.PreventiveContract("dv8/y0/yield", 8., 0., 1.)
    e.machine.phase = ManeuverPhase.COMMITTED
    e.preparation = arms._Preparation(q, 61 * 50_000_000, 16.45, 0., 0., lateral_dropped=True,
                                      protective_decel_mps2=-5., speed_floor_mps=8.45, handback_s=5.)
    return e


def test_extended_bounded_decel_holds_at_van_bumper_until_scene_clears():
    e = _extended_bounded_decel()
    e.preparation = replace(e.preparation, v0=13., speed_floor_mps=5.)
    for tick in range(107, 116):
        t = (115 - tick) * DT
        obs = _approach(tick, 6.972 * t + .5 * 3.8 * t**2, 3.85, speed=6.972 + 3.8 * t, accel=-3.8)
        scene = _scene(obs)
        assert scene.occluder is not None and scene.obstacle.s_lo > 0.
        if tick == 115:
            # At zero bumper gap, even the first recovery tick (62.5% brake) overshoots.
            assert obs.visible_front_tracks[0]["gap_m"] == 0.
            assert e._front_stop_decel() == pytest.approx(3.8)
            hold, ramp = e._executable_front_margins(
                obs, scene, (-6., -3.75), *e._v42_delay_bounds(obs), horizon=8., include_hidden=True,
                hidden_only=True, stop_only=True, front_stop_decel=3.8, stop_before_only=True)
            assert hold == pytest.approx(.004, abs=.001) and ramp == pytest.approx(-.104, abs=.001)
        receipt = _step(e, obs)
        assert receipt.guard_state == "ACTIVE" and e.machine.phase == ManeuverPhase.COMMITTED
        assert e.protective_handoff_mode == "BOUNDED_DECEL" and receipt.u_selected.brake == 1.
    obs = _observation(tick=116, speed_mps=6.972 - 3.8 * DT, accel_mps2=-3.8)
    assert _scene(obs) is None
    receipt = _step(e, obs)
    assert e.machine.phase == ManeuverPhase.RECOVERING and e.preparation is None
    assert e._v5_degraded_monitor_latched
    assert receipt.arbitration_reason == "recovery_handoff" and receipt.u_selected.brake == .625


@pytest.mark.parametrize("tick,gap,visible,reason", [
    (106, 3.91, _track("vehicle", 6., -3.5, 8.45), "recovery_handoff"),
    (101, 3.91, _track("pedestrian", 25., 0.), "visible_emergency"),
    (115, 0., _track("pedestrian", 1., 1.5), "recovery_handoff"),
    (115, 0., _track("pedestrian", 25., 0.), "visible_emergency"),
])
def test_extended_bounded_decel_releases_when_visible_actor_clears_occluder(tick, gap, visible, reason):
    e = _extended_bounded_decel()
    obs = _observation(_track("occluder", gap, 3.85), visible, tick=tick, speed_mps=8.45)
    assert _scene(obs).occluder is None
    receipt = _step(e, obs)
    assert receipt.guard_state == "ACTIVE"
    assert e.machine.phase == ManeuverPhase.RECOVERING and e.preparation is None
    assert receipt.arbitration_reason == reason
    if reason == "visible_emergency":
        assert e.emergency_active and receipt.u_selected.brake > 0.
    else:
        assert receipt.u_selected.throttle > 0.


def test_extended_bounded_decel_visible_hazard_blocks_edge_release_with_active_occluder():
    e = _extended_bounded_decel()
    obs = _approach(115, 0., 3.85, speed=8.45, accel=0.)
    scene = _scene(obs)
    assert scene.occluder is not None
    # The scene builder normally clears the occluder for any visible actor.
    pedestrian = _track("pedestrian", 1., 1.5)
    obs = replace(obs, visible_front_tracks=(*obs.visible_front_tracks, pedestrian))
    with patch.object(e, "_decision_scene", return_value=scene):
        receipt = _step(e, obs)
    assert e.machine.phase == ManeuverPhase.COMMITTED and e.protective_handoff_mode == "BOUNDED_DECEL"
    assert receipt.u_selected.throttle == 0.


def test_extended_bounded_decel_brakes_for_imminent_collision_at_occluder_edge():
    e = _extended_bounded_decel()
    obs = _observation(_track("occluder", 0., 3.85), _track("pedestrian", 1., 0.), tick=115, speed_mps=8.45)
    receipt = _step(e, obs)
    assert e.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK and receipt.u_selected.brake == 1.
    assert receipt.arbitration_reason == "visible_emergency"


def test_stop_before_margin_rejects_pass_credit_and_includes_pending_travel():
    actor = arms._LongitudinalMotion(0.)
    fast, pending = arms._LongitudinalMotion(10.), arms._LongitudinalMotion(12.)
    envelope = arms._FrontEnvelope(fast, fast, pending)
    # Both motions have already passed the far face when the overlap begins.
    overlap = (actor, 1., 2., 2., 8.)
    assert envelope.front_margin(*overlap) == 2.
    assert fast.front_margin(*overlap, stop_before_only=True) == 2. - 20.
    assert envelope.front_margin(*overlap, stop_before_only=True) == 2. - 24.


def test_deep_hidden_overlap_keeps_bounded_brake_and_floor_coast_until_matched():
    options = dict(library_version="v3", monitor_version="predictive_v1", lane_verifier_version="actual_v1",
                   enable_protective_handoff=True)
    legacy = arms.UnifiedContingencyExecutor("HEGEL_TREE", _CONFIG, **options)
    e = arms.UnifiedContingencyExecutor("HEGEL_TREE", _CONFIG, enable_v5_hidden_physics=True, **options)
    q = lattice.PreventiveContract("dv5.5/y0/yield", 5.5, 0., 1.)
    e.machine.phase = ManeuverPhase.COMMITTED
    e.preparation = arms._Preparation(q, 58 * 50_000_000, 16.15, 0., 0., lateral_dropped=True,
                                      protective_decel_mps2=-5., speed_floor_mps=10.65)
    box = dict(ego_half_length_m=2.3959, ego_half_width_m=1.08)
    coast = Command(0., 0., 0.)
    targets = (-_CONFIG.ego_brake_mps2, 0.)
    obs = _approach(90, 11., 3.5, 12.48, -3.947, **box)
    scene = _scene(obs)
    args = (obs, scene, (3., *targets), *e._v42_delay_bounds(obs))
    sweep = dict(horizon=8., include_hidden=True, hidden_only=True, stop_only=True, front_stop_decel=3.8)
    clamped = e._executable_front_margins(*args, **sweep)
    assert clamped[0] == clamped[1] == clamped[2] == pytest.approx(-2.8959)
    base, brake, roll = e._executable_front_margins(*args, **sweep, stop_before_only=True)
    assert base + arms._ROUND_OFF_M < roll < brake < clamped[0]
    # Only an explicit degraded envelope permits the near-face comparison.
    with patch.object(e, "_executable_front_margins", wraps=e._executable_front_margins) as margins:
        assert e._protective_front_checks(obs, scene, _BASE, targets) == (
            legacy._protective_front_checks(obs, scene, _BASE, targets))
        assert not margins.call_args.kwargs["stop_before_only"]
        assert e._protective_front_checks(obs, scene, _BASE, targets, front_stop_decel=3.8) == [True, True]
        assert margins.call_args.kwargs["stop_before_only"]
    assert _step(e, obs).u_selected.brake == 1.

    # Feed consecutive speed observations down to the floor, then keep BASE at full throttle.
    gap, speed = 11., 12.48
    for tick in range(91, 106):
        next_speed = max(10.65, speed - 3.81 * DT)
        gap -= .5 * DT * (speed + next_speed)
        obs = _approach(tick, gap, 3.5, next_speed, (next_speed - speed) / DT, **box)
        speed = next_speed
        command = _step(e, obs).u_selected
        assert e.machine.phase == ManeuverPhase.COMMITTED and e.protective_handoff_mode == "BOUNDED_DECEL"
        assert e._physical_checks["front_ok"] and command.throttle == 0.
        if speed == 10.65:
            assert command == coast
    obs = _approach(106, gap - speed * DT, 3.5, speed, 0., **box)
    assert e._protective_front_checks(obs, _scene(obs), coast, (0.,), front_stop_decel=3.8) == [False]
    assert _step(e, obs, base=coast).u_selected == coast
    assert e.machine.phase == ManeuverPhase.RECOVERING and e.preparation is None


@pytest.mark.parametrize("wait_mode", ["full_wait", "masked_wait", "policy_wait"])
def test_unified_initiation_uses_only_verified_authorized_yield_contracts(tmp_path, wait_mode):
    opts = dict(action=_FIRM, enable_v5_hidden_physics=True, wait_mode=wait_mode)
    standard = _ready_tree(tmp_path, **opts)
    obs = _approach(gap=22.)
    _step(standard, obs)
    assert standard._wait_decision.contract_id is None
    assert all(row.status == lattice.Feasibility.PHYSICALLY_INFEASIBLE
               for row in standard._immediate.values())
    assert _code(standard) == "NO_IMMEDIATE_STOP_CONTRACT"

    e = _ready_tree(tmp_path, **opts, enable_v5_unified_initiation=True)
    assert e.last_applied.gear == 0 and e.tree.ownership.can_start
    receipt = _step(e, obs)
    assert e.snapshot == standard.snapshot and e.mask == standard.mask
    assert e.leaf_support_state == "ACTIVE" and e.authority_mode == "CALIBRATED_GUARD"
    assert set(e._immediate) - set(standard._immediate) == {
        f"dv{dv:g}/y0/yield" for dv in (4.5, 5.5, 6.5, 8.)}
    assert e.selected_contract_id == "dv4.5/y0/yield" and e.machine.phase == ManeuverPhase.PREPARING
    assert e.preparation.revision is None and receipt.u_selected.brake > 0.
    row = e._immediate[e.selected_contract_id]
    assert row.reason == "verified" and row.continuation_mode == "STOP" and .3 < row.front_margin < 1.5
    # Larger margins on dynamically infeasible yields cannot displace the sole verified yield.
    for key in ("dv5.5/y0/yield", "dv6.5/y0/yield", "dv8/y0/yield"):
        assert e._immediate[key].front_margin >= 1.5 and e._immediate[key].reason == "dynamics"
    decision = e._wait_decision
    assert decision.wait_mode == wait_mode and decision.activate and _code(e) == "ACTIVATE"
    assert (e.j_base, e.j_imm, e.vop_b0, e.vop_d, e.w_wait_full) == (
        decision.u_b0, decision.u_imm, decision.vop_b0, decision.vop_d, decision.w_wait_full)
    _step(e, _approach(31, 21.23, speed=15.37))
    assert _code(e) == "MANEUVER_OWNED"
    assert not any(key.endswith("/yield") for key in e._immediate)


@pytest.mark.parametrize("wait_mode", ["full_wait", "masked_wait", "policy_wait"])
def test_yield_margin_filters_immediate_and_delayed_starts(tmp_path, wait_mode):
    e = _ready_tree(tmp_path, action=_FIRM, wait_mode=wait_mode, enable_v5_hidden_physics=True,
                    enable_v5_unified_initiation=True)
    _step(e, _approach(gap=37., y=3.85, speed=16., accel=0.))
    assert 1.5 < e._immediate["dv5.5/y0/yield"].front_margin < 1.5 + .3 * 5.5
    assert e.selected_contract_id == "dv6.5/y0/yield"
    assert e._immediate[e.selected_contract_id].front_margin >= 1.5 + .3 * 6.5
    decision = e._wait_decision
    assert decision.j_imm_full > decision.u_imm
    assert decision.best_wait_policy_id == "mitigation"
    assert decision.best_wait_allowed_by_leaf
    assert decision.executable_wait_utility == decision.masked_wait_utility == decision.full_wait_utility


@pytest.mark.parametrize("wait_mode", ["full_wait", "masked_wait", "policy_wait"])
def test_robust_yield_cannot_defer_to_a_thin_delayed_policy(tmp_path, wait_mode):
    # With the default nominal brake and gear zero, the thin 0.25 s wait outscores the robust start.
    config = _tree_config(tmp_path, _FIRM, ego_delay_s=.3, wait_mode=wait_mode,
                          enable_v5_hidden_physics=True, enable_v5_unified_initiation=True)
    worker = matrix._tree_worker()
    worker.handle(dict(cmd="reset", episode_id="yield", mode="contingency", config=config))
    ticks = []
    for tick in range(31):
        anchor = tick == 30
        obs = _approach(tick, 37.8, 3.85, speed=16.14, accel=.065) if anchor else _observation(tick=tick)
        cues = [dict(kind="occluder", score=.25)] if anchor else []
        step = make_step(obs.decision_ns, obs.ego, list(obs.visible_front_tracks), [], [], [], cues)
        offer = worker.handle(step)
        receipt = worker.handle(dict(cmd="feedback", applied=offer["u_selected"]))
        ticks.append(dict(observation=step, receipt=receipt, anchor=anchor, replay=anchor))

    e = worker.executor
    assert e.last_applied.gear == 0 and e._front_stop_decel() == 3.8
    assert receipt["trigger_status"] == "ACTIVATE" and receipt["selected_contract_id"] == "dv6.5/y0/yield"
    assert e.machine.phase == ManeuverPhase.PREPARING
    assert e._immediate["dv6.5/y0/yield"].front_margin == pytest.approx(4.26, abs=.01)
    assert receipt["j_imm_full"] > receipt["j_imm"]
    assert receipt["best_wait_policy_id"] == "mitigation"
    assert receipt["w_wait_full"] == receipt["j_025"] == receipt["j_050"] == receipt["j_base"]

    bank = list(matrix._bank_diagnostics(dict(config=config, ticks=ticks)))[-1]
    scores = {k: receipt[k] for k in ("j_base", "j_imm", "j_000", "j_025", "j_050", "w_wait_full",
                                     *matrix.telemetry._WAIT_FIELDS)}
    assert {k: bank[k] for k in scores} == scores
    pools = bank["full_bank"]["pools"]
    assert pools["0.0"]["dv5.5/y0/yield@0.0"] == receipt["j_imm_full"]
    assert pools["0.0"]["dv6.5/y0/yield@0.0"] == receipt["j_imm"]
    assert "dv8/y0/yield@0.25" in pools["0.25"]
    excluded = {"dv5.5/y0/yield@0.25", "dv6.5/y0/yield@0.25", "dv6.5/y0/yield@0.5"}
    assert all(excluded.isdisjoint(pool) for pool in pools.values())
    assert excluded.isdisjoint(r["policy_id"] for r in bank["full_bank"]["evaluations"])

    # Omit worker scores so the sidecar must reconstruct them from observable packets.
    for key in scores:
        receipt.pop(key)
    manifest = dict.fromkeys(matrix.telemetry.JOIN_KEYS, "yield")
    row = matrix._decision_records(manifest, dict(config=config, decisions=ticks), None, None)[-1]
    assert {k: row[k] for k in scores} == scores
    assert row["full_bank"] == bank["full_bank"]


@pytest.mark.parametrize("with_cue", [False, True])
def test_lag_buffer_selects_deeper_yield_on_reconstructed_approach(tmp_path, with_cue):
    e = _ready_tree(tmp_path, action=_FIRM, enable_v5_hidden_physics=True, enable_v5_unified_initiation=True)
    # Reconstruct the rounded 20/E state using the straight-lane fixture and a small positive acceleration.
    obs = _approach(30, 37.8, 3.85, speed=16.14, accel=.065)
    if with_cue:
        obs = replace(obs, front_cues=(dict(kind="occluder", score=.5),))
    with patch.object(arms, "evaluate_action_consistent_trigger", wraps=evaluate_action_consistent_trigger) as trigger:
        _step(e, obs)
    assert e._front_stop_decel() == 3.8 and e.config.ego_delay_s == .3
    thin, robust = "dv5.5/y0/yield", "dv6.5/y0/yield"
    assert e._immediate[thin].front_margin == pytest.approx(2.01, abs=.01)
    assert e._immediate[robust].front_margin == pytest.approx(4.26, abs=.01)
    standard, candidates = (call.args[0] for call in trigger.call_args_list)
    excluded = {thin + "@0.0", thin + "@0.25", robust + "@0.25"}
    assert excluded.isdisjoint(r.policy_id for r in candidates.evaluations)
    assert all(excluded.isdisjoint(pool) for pool in candidates.pools.values())
    assert robust + "@0.0" in candidates.pools[0.]
    assert candidates.benign_utilities.keys() == candidates.pools[0.].keys()
    assert tuple(r for r in candidates.evaluations if r.contract_id in standard.contracts) == standard.evaluations
    assert trigger.call_args.kwargs["mask"] == e._allowed_standard_ids() | {
        q.contract_id for q in e._initiation_yield_grid()[1:]}
    assert e._wait_decision.contract_id == robust
    if not with_cue:
        # The independent gain gate opens one tick later with the default uncued prior.
        assert e.trigger_reason == "insufficient_base_gain" and e.preparation is None
        _step(e, _approach(31, 37.8 - 16.14 * DT, 3.85, speed=16.14, accel=.065))
    assert e.selected_contract_id == robust and e.machine.phase == ManeuverPhase.PREPARING
    assert e._immediate[robust].front_margin >= 1.5 + e.config.ego_delay_s * 6.5
    assert e.preparation.v0 - e.preparation.contract.delta_v == pytest.approx(9.64)


def test_yield_lag_threshold_is_inclusive_and_falls_back_to_positive_margins(tmp_path):
    e = _ready_tree(tmp_path, action=_FIRM, enable_v5_hidden_physics=True, enable_v5_unified_initiation=True)
    obs = _approach(gap=37., y=3.85, speed=16., accel=0.)
    _step(e, obs)
    yields = e._initiation_yield_grid()[1:]
    library = e._verified_library(obs, _scene(obs), contracts=(e.grid[0], *yields))
    thin, deeper = "dv5.5/y0/yield", "dv6.5/y0/yield"

    def policies(margin):
        margins = {thin: 2., deeper: margin, "dv8/y0/yield": 0.}
        rows = tuple(r._replace(front_margin=margins[r.contract_id])
                     if r.delay_s == 0. and r.contract_id in margins else r for r in library.evaluations)
        _, candidates, _ = e._initiation_banks(replace(library, evaluations=rows), yields)
        return {r.policy_id for r in candidates.evaluations if r.policy_id in candidates.pools[0.]}

    threshold = 1.5 + e.config.ego_delay_s * 6.5
    assert policies(threshold) == {deeper + "@0.0"}
    assert policies(threshold - 1.e-6) == {thin + "@0.0", deeper + "@0.0", thin + "@0.25", deeper + "@0.25"}


def _standard_approach_executors(tmp_path):
    # Reproduce the 28/E routing and support windows, starting both controllers in BASE.
    root = dict(test=dict(feature="expansion_milli", ge=500), no=dict(leaf=dict(_FIRM, duration="EARLY")),
                yes=dict(leaf=dict(_FIRM, lat="AWAY")))
    tree = dict(schema="hegel-tree/1", library_version="v3", root=root)
    path = tmp_path / "approach.json"
    path.write_text(json.dumps(tree))
    compiled = compile_tree(tree, library_version="v3")
    leaf = dict(status="ACTIVE_ELIGIBLE", eligible=True, n_families=4, n_independent_roots=4,
                n_towns=2, n_distinct_towns=2, category=["tree"], dimensions=["stop_margin_mm"],
                center=[0.], shrinkage=.2)
    support = dict(tree_sha256=compiled.tree_sha256, compiled_bytecode_digest=compiled.compiled_bytecode_digest,
                   leaves={"0": dict(leaf, covariance=[[20000.**2]]), "1": dict(leaf, covariance=[[1000.**2]])})
    return tuple(arms.UnifiedContingencyExecutor(
        "HEGEL_TREE", witness.CONFIG, tree_json_path=path, leaf_support=support, library_version="v3",
        lane_verifier_version="actual_v1", monitor_version="predictive_v1", wait_mode="masked_wait", **options)
        for options in (_V42, _V5_FULL))


@pytest.mark.parametrize("side", [-1, 1])
def test_v5_full_standard_initiation_preserves_v42_commitment_and_revision(tmp_path, side):
    # Rounded speed, acceleration and nominal stop margin (mm) from the 28/E witness.
    measurements = (
        (14.608, .251, 12531), (14.593, -.301, 11842), (14.605, .253, 11077),
        (14.590, -.302, 10388), (14.599, .171, 9635), (14.573, -.524, 8977),
        (14.564, -.161, 8269), (14.521, -.865, 7657), (14.496, -.513, 6997),
        (14.434, -1.227, 6435), (14.392, -.841, 5822), (14.314, -1.556, 5306),
        (14.259, -1.100, 4731), (14.168, -1.820, 4253), (14.106, -1.239, 3701),
        (14.005, -2.020, 3253), (13.945, -1.207, 2702), (13.836, -2.177, 2280),
        (13.787, -.976, 1705), (13.673, -2.277, 1301), (13.643, -.614, 686),
    )
    reference, current = _standard_approach_executors(tmp_path)
    config = reference.config
    target = f"dv6.5/y{-.15 * side:g}/yield"
    for tick in range(28, 114):
        y = 0.
        if tick < 58:
            gap, speed, accel = 34.696 + .73 * (58 - tick), 14.608, .251
        elif tick <= 78:
            speed, accel, mm = measurements[tick - 58]
            gap = mm / 1000. + speed * config.ego_delay_s + speed**2 / (2. * config.ego_brake_mps2)
        else:
            # Follow the admitted V4.2 overlay through the executable stop veto and bounded hold.
            t = (tick - 78) * DT
            gap, speed, accel, y = witness.GAP - profile.x(t), profile.v(t), profile.a_long(t), profile.y(t)
        obs = witness._observation(tick, gap, speed, accel, y)
        if side < 0:
            obs = replace(obs, visible_front_tracks=(_track("occluder", gap, -3.2 - y),))
        if tick < 58:
            for e in (reference, current):
                e._record_front(obs)
            continue
        before, after = (_step(e, obs, base=witness.BASE) for e in (reference, current))
        assert replace(after, trace_digest=before.trace_digest) == before, tick
        assert current.last_applied.gear == 0 and current._front_stop_decel() == 3.8
        assert current._v5_last_issued_gain == 3.8
        assert current.machine.phase == reference.machine.phase == (
            ManeuverPhase.PREPARING if tick == 58 else ManeuverPhase.COMMITTED), tick
        assert current.selected_contract_id == reference.selected_contract_id == (
            "dv2/y0/early" if tick < 78 else target), tick
        assert current.revision_applied is (tick == 78)
        assert current.protective_handoff_mode == reference.protective_handoff_mode == (
            "BOUNDED_DECEL" if tick >= 108 else None), tick
        assert not current.monitor_record["prefilter_triggered"] and not current._handoff_rearm_required
        if tick == 78:
            profile = revision_verifier.combined_profile(witness._scene(obs), reference.preparation, 1.)


def test_v5_full_extended_initiation_keeps_degraded_braking_through_handoff(tmp_path):
    e = _ready_tree(tmp_path, action=dict(_FIRM, duration="EARLY"), **_V5_FULL)
    for tick in range(30, 58):
        e._record_front(_observation(tick=tick))
    gap, speed, accel = 32.5, 16., 0.
    pedals = [0.] * 3
    for tick in range(58, 116):
        obs = (_approach(tick, gap, 3.85, speed, accel) if gap >= 0. else
               _observation(tick=tick, speed_mps=speed, accel_mps2=accel))
        command = _step(e, obs).u_selected
        assert command.gear == 0 and e._front_stop_decel() == pytest.approx(3.8)
        if gap >= 0.:
            assert e.machine.phase == (ManeuverPhase.PREPARING if tick == 58 else ManeuverPhase.COMMITTED)
            assert e.selected_contract_id == "dv8/y0/yield" and e.preparation.revision is None
            assert e._v5_last_issued_gain == pytest.approx(3.8)
            assert e.protective_handoff_mode == ("BOUNDED_DECEL" if tick >= 82 else None)
            assert e._locus_veto_latched is (tick >= 82)
            if tick < 100:
                assert command.brake * 3.8 == pytest.approx(min(3.8, .25 + .5 * (tick - 58)))
            elif tick == 100:
                assert command.brake * 3.8 == pytest.approx(3.4)
        else:
            assert e.machine.phase == (ManeuverPhase.RECOVERING if tick < 115 else ManeuverPhase.BASE)
            assert speed == pytest.approx(8.)
        # The measured speed trails applied braking by three ticks.
        pedals.append(command.brake)
        accel = -3.8 * pedals[-4]
        gap -= DT * (speed + .5 * DT * accel)
        speed += DT * accel
    assert e.machine.phase == ManeuverPhase.BASE


def test_mild_degraded_approach_keeps_standard_revision_bank(tmp_path):
    e = _ready_tree(tmp_path, action=dict(_FIRM, duration="EARLY"), **_V5_FULL)
    e.machine.phase = ManeuverPhase.COMMITTED
    e.owner_leaf = e.tree.ownership.update("COMMITTED", "")
    q = next(q for q in e.grid if q.contract_id == "dv2/y0/early")
    e.preparation = arms._Preparation(q, 1_100_000_000, 12.5, 0., 0., override_s=1.55)
    obs = _approach(30, 21.9, 3.85, speed=12.5, accel=0.)
    verify = revision_verifier.evaluate_owned_revision_bank
    with patch.object(arms, "evaluate_owned_revision_bank", wraps=verify) as revision:
        _step(e, obs)
    assert e._front_stop_decel() == 3.8
    args, kwargs = revision.call_args
    assert kwargs["front_stop_decel"] is None and not kwargs["allow_v5_yield_escalation"]
    assert e._revision_decision.keep_eval.reason == "verified"
    assert all(row.target.delta_v <= 3. for row in e._revision_decision.evaluations)
    assert e.selected_contract_id == q.contract_id and not e.revision_applied
    # The same owned reference would jump straight to dv8 with the extended bank.
    expanded = verify(*args, **dict(kwargs, front_stop_decel=3.8, allow_v5_yield_escalation=True))
    assert expanded.activate and expanded.best_eval.target.delta_v == 8.


@pytest.mark.parametrize("duration", ["EARLY", "FULL"])
@pytest.mark.parametrize("dv,a0,gap,levels,selected", [
    (4.5, 0., 32., [5.5, 6.5, 8.], 6.5), (6.5, .5, 31.5, [8.], 8.),
])
def test_owned_extended_yield_strengthens_on_either_firm_leaf(tmp_path, duration, dv, a0, gap, levels, selected):
    e = _ready_tree(tmp_path, action=dict(_FIRM, duration=duration), **_V5_FULL)
    owned = lattice.PreventiveContract(f"dv{dv:g}/y0/yield", dv, 0., 1.)
    e.machine.phase = ManeuverPhase.COMMITTED
    e.owner_leaf = e.tree.ownership.update("COMMITTED", "")
    e.preparation = arms._Preparation(owned, 1_400_000_000, 16., a0, 0., override_s=1.55)
    obs = _approach(30, gap, 3.85, speed=16., accel=0.)
    target = next(q for q in e.grid if q.contract_id == f"dv3/y0/{duration.lower()}")
    for flags in (dict(allow_yield_bank=True), dict(allow_v5_yield_escalation=True)):
        bank = revision_verifier.evaluate_owned_revision_bank(
            _scene(obs), e.preparation, .1, (target,), leaf_path="", prior=.5, front_stop_decel=3.8,
            conditional_recovery=True, **flags)
        assert bank.keep_eval.reason == "front" and not bank.evaluations

    _step(e, obs)
    assert target.contract_id in e._allowed_standard_ids()
    bank = e._revision_decision
    assert bank.keep_eval.reason == "front" and bank.activate
    assert [(r.target.delta_v, r.target.lateral, r.target.duration_fraction)
            for r in bank.evaluations if r.delay_s == 0.] == [(level, 0., 1.) for level in levels]
    assert e.revision_applied and e.tree.ownership.revision_count == 1
    assert e.preparation.contract == owned and e.preparation.revision.delta_v == selected - dv
    assert e.selected_contract_id == f"dv{selected:g}/y0/yield" and bank.best_eval.front_margin > 0.
    assert e.machine.phase == ManeuverPhase.COMMITTED and e._physical_checks["front_ok"]


@pytest.mark.parametrize("dv,levels", [(3., [4.5, 5.5, 6.5, 8.]), (5.5, [6.5, 8.]), (6.5, [8.]), (8., [])])
def test_yield_escalation_respects_direction_dropped_shift_and_ceiling(dv, levels):
    scene = _scene(_approach(30, 22., 3.85, speed=16., accel=0.))
    owned = lattice.PreventiveContract("owned", dv, .15, 1.)
    targets = [q for q in lattice.GRID_V3 if q.delta_v == 3. and abs(q.lateral) == .15]
    for dropped in (False, True):
        prep = arms._Preparation(owned, 1_400_000_000, 16., 0., 0., override_s=1.55, lateral_dropped=dropped)
        bank = revision_verifier.evaluate_owned_revision_bank(
            scene, prep, .1, targets, leaf_path="", prior=.5, front_stop_decel=4.2, conditional_recovery=True,
            side_clear_fn=lambda _: True, allow_yield_bank=True, allow_v5_yield_escalation=True)
        assert bank.keep_eval.reason == "front"
        expected = [] if dropped else [(level, .15) for level in levels]
        assert [(r.target.delta_v, r.target.lateral) for r in bank.evaluations if r.delay_s == 0.] == expected


@pytest.mark.parametrize("gear,speed,gap,immediate,reason", [
    (0, 17., 35., "dv3/y0/early", "delayed_option_superior"),
    (0, 17., 34.25, "dv8/y0/yield", "insufficient_base_gain"),
    (0, 16., 31., "dv8/y0/yield", "threshold_met"),
    (0, 13., 35., "dv2/y0/early", "delayed_option_superior"),
    (1, 17., 35., "dv3/y0/early", "delayed_option_superior"),
    (1, 12.5, 14., None, "no_immediate_contract"),
])
def test_early_leaf_extends_only_an_empty_immediate_bank_in_worker_and_replay(
        tmp_path, gear, speed, gap, immediate, reason):
    config = _tree_config(tmp_path, dict(_FIRM, duration="EARLY"), **asdict(_CONFIG), **_V5_FULL)
    worker = matrix._tree_worker()
    worker.handle(dict(cmd="reset", episode_id="early", mode="contingency", config=config))
    ticks = []
    for tick in range(31):
        obs = _observation(tick=tick) if tick < 30 else _approach(tick, gap, speed=speed, accel=0.)
        step = make_step(obs.decision_ns, obs.ego, list(obs.visible_front_tracks), [], [], [], [])
        offer = worker.handle(step)
        applied = dict(offer["u_selected"], gear=gear)
        receipt = worker.handle(dict(cmd="feedback", applied=applied))
        ticks.append(dict(observation=step, receipt=receipt))
    e = worker.executor
    assert e._allowed_standard_ids() == {"dv2/y0/early", "dv3/y0/early"}
    assert e._wait_decision.contract_id == immediate
    assert e.trigger_reason == reason
    assert e.selected_contract_id == (immediate if reason == "threshold_met" else None)
    yields = e._initiation_yield_grid()[1:]
    assert [q.delta_v for q in yields] == [4.5, 5.5, 6.5, 8.]
    assert all(q.duration_fraction == 1. and q.lateral == 0. for q in yields)
    if immediate and immediate.endswith("/yield"):
        assert e._immediate[immediate].front_margin >= 1.5 + _CONFIG.ego_delay_s * 8.
        assert e.j_imm > e.j_base
    else:
        assert not any(key.endswith("/yield") for key in e._immediate)
    if gear == 1:
        assert e._front_stop_decel() is None
        reference = lattice.evaluate_backward_library(_scene(obs), lattice.GRID_V3, conditional_recovery=True)
        assert e._immediate == {r.contract_id: r for r in reference if r.delay_s == 0.}

    scores = {k: receipt.pop(k) for k in ("j_base", "j_000", "j_025", "j_050")}
    manifest = dict.fromkeys(matrix.telemetry.JOIN_KEYS, "early")
    row = matrix._decision_records(manifest, dict(config=config, decisions=ticks), None, None)[-1]
    assert {k: row[k] for k in scores} == scores
    assert {r["contract_id"] for r in row["full_bank"]["evaluations"]} == set(e._immediate)


def test_unified_initiation_never_expands_an_unsupported_leaf_or_certifies_unsafe_yields(tmp_path):
    options = dict(enable_v5_hidden_physics=True, enable_v5_unified_initiation=True)
    e = _ready_tree(tmp_path, action=_FIRM, support=dict(center=[0.]), **options)
    r = _step(e, _approach())
    assert r.u_selected == _BASE and e.preparation is None
    assert not any(key.endswith("/yield") for key in e._immediate)
    assert e.leaf_support_state == "OUT" and e.route_status == "UNSUPPORTED_LEAF_PASS"
    assert _code(e) == "UNSUPPORTED_LEAF"
    # High speed and gear alone do not certify the deeper bank at zero initial deceleration.
    e = _ready_tree(tmp_path, action=_FIRM, **options)
    _step(e, _approach(accel=0.))
    assert e.preparation is None and _code(e) == "NO_IMMEDIATE_STOP_CONTRACT"


@pytest.mark.parametrize("blocked", [True, False])
def test_extended_side_filter_respects_leaf_direction_and_occupied_side(tmp_path, blocked):
    e = _ready_tree(tmp_path, action=dict(_FIRM, lat="AWAY"), enable_v5_hidden_physics=True,
                    enable_v5_unified_initiation=True)
    obs = _approach(gap=22., y=-3.2, accel=-2.625, blocked=blocked)
    _step(e, obs)
    grid = e._initiation_yield_grid()
    assert {q.lateral for q in grid[1:]} == {.15, .25, .4}
    bank = e._verified_library(obs, _scene(obs), contracts=grid)
    best = arms._best_now(bank, e.front_prior_score, contracts_by_id={q.contract_id: q for q in grid})
    assert (best is None) == blocked
    assert e.selected_contract_id == (None if blocked else "dv4.5/y0.15/yield")
    assert _code(e) == ("SIDE_VETO" if blocked else "ACTIVATE")


def test_arrival_guard_is_independent_of_hidden_physics_and_telemetry_is_local(tmp_path):
    obs = _approach(y=3.2, accel=0.)
    legacy = _ready_tree(tmp_path)
    _step(legacy, obs)
    assert legacy.continuation_mode == "CONTINUE_CLEAR"
    assert "v5_non_intervention_reason" not in legacy.last_v42_telemetry
    e = _ready_tree(tmp_path, enable_v5_unified_initiation=True)
    silent = _ready_tree(tmp_path, enable_v5_unified_initiation=True)
    silent.enable_v42_telemetry(False)
    assert _step(e, obs) == _step(silent, obs)
    assert e._wait_decision.activate and e.preparation is None
    assert not e.trigger_activate and _code(e) == "NO_IMMEDIATE_STOP_CONTRACT"


def test_structured_wait_and_missing_locus_telemetry(tmp_path):
    e = _ready_tree(tmp_path, action=_FIRM, enable_v5_unified_initiation=True)
    _step(e, _approach(gap=15., y=3.5, accel=0.))
    assert e.trigger_reason == "delayed_option_superior" and _code(e) == "WAIT_SUPERIOR"
    _step(e, _observation(tick=31))
    assert _code(e) == "NO_OBSERVABLE_LOCUS"


@pytest.mark.parametrize("thresholds,expected", [
    (dict(gamma_b=1.), "INSUFFICIENT_BASE_GAIN"), (dict(gamma_d=1.), "INSUFFICIENT_DELAY_GAIN"),
])
def test_extended_grid_respects_gain_thresholds(tmp_path, thresholds, expected):
    e = _ready_tree(tmp_path, action=_FIRM, thresholds=thresholds, enable_v5_hidden_physics=True,
                    enable_v5_unified_initiation=True)
    _step(e, _approach(gap=22.))
    assert e._wait_decision.contract_id == "dv4.5/y0/yield"
    assert not e.trigger_activate and _code(e) == expected


def test_missing_inputs_and_guard_failures_do_not_authorize_initiation(tmp_path):
    options = dict(enable_v5_hidden_physics=True, enable_v5_unified_initiation=True)
    for sensor, code in (("rear", "STALE_OBSERVATION"), ("lidar", "SEARCH_UNRESOLVED")):
        e = _ready_tree(tmp_path, action=_FIRM, **options)
        obs = _approach()
        _step(e, replace(obs, packets=tuple(p for p in obs.packets if p.sensor != sensor)))
        assert _code(e) == code and e.preparation is None
    e = _ready_tree(tmp_path, action=_FIRM, **options)
    _step(e, _approach(speed=32.))
    assert _code(e) == "GUARD_INACTIVE" and not any(k.endswith("/yield") for k in e._immediate)
    e = _ready_tree(tmp_path, action=dict(_FIRM, lat="AWAY"), **options)
    _step(e, _approach(geometry_valid=False))
    assert _code(e) == "LANE_VETO" and e.preparation is None


@pytest.mark.parametrize("name", _V5_OFF)
def test_independent_reset_flags_bind_only_enabled_state(name):
    factory = arms.UnifiedContingencyExecutor.from_reset_config
    e = factory(dict(arm="HEGEL_TREE"), **{name: True})
    assert e._v5_last_issued_gain is None
    assert e.settings.keys() & _V5_OFF.keys() == {name}
    assert e.settings == factory(dict(arm="HEGEL_TREE", **{name: True})).settings
    assert e.settings_digest != factory(dict(arm="HEGEL_TREE")).settings_digest
    with patch.object(e, "_offer", wraps=e._offer) as offer:
        _step(e, _observation())
    state = offer.call_args.args[-1]
    expected = {
        "enable_track_memory": {"v5_track_memory"},
        "enable_v5_hidden_physics": {"v5_measured_brake_decel", "v5_measured_brake_gear", "v5_brake_window",
                                     "v5_degraded_monitor_latched", "v5_fallback_hidden_veto", "v5_last_issued_gain",
                                     "v5_extended_fallback", "v5_locus_absent_ticks", "v5_last_occluder_gap"},
        "enable_v5_locus_latch": {"v5_locus_veto_latched", "v5_locus_absent_ticks", "v5_last_occluder_gap"},
        "enable_v5_unified_initiation": set(),
    }
    assert {k for k in state if k.startswith("v5_")} == expected[name]
    assert hasattr(e, "_v5_brake_window") is (name == "enable_v5_hidden_physics")
    with pytest.raises(ValueError, match=name):
        factory(dict(arm="B0", **{name: True}))


def test_standalone_hidden_physics_binds_locus_history_in_causal_state_digest():
    digests = set()
    for gap, tick in ((24., 29), (25., 29), (24., 28)):
        e = arms.UnifiedContingencyExecutor("HEGEL_TREE", _CONFIG, enable_v5_hidden_physics=True)
        # Vary only the remembered gap or absence count, keeping all other inputs identical.
        e._observe_locus(_approach(tick, gap))
        if tick == 28:
            e._observe_locus(_observation(tick=29))
        _step(e, _observation(tick=30))
        digests.add(e.decision_state_digest)
    assert len(digests) == 3


def test_degraded_monitor_latch_bound_in_causal_state_digest():
    clear, latched = (arms.UnifiedContingencyExecutor("HEGEL_TREE", _CONFIG, **_V5_FULL) for _ in range(2))
    latched._v5_degraded_monitor_latched = True
    obs = _observation(tick=30)
    before, after = (_step(e, obs) for e in (clear, latched))
    assert not clear._v5_degraded_monitor_latched and latched._v5_degraded_monitor_latched
    assert replace(after, trace_digest=before.trace_digest) == before
    assert clear.decision_state_digest != latched.decision_state_digest
    assert before.trace_digest != after.trace_digest


def _batch(tmp_path, **options):
    path = tmp_path / "batch.json"
    row = dict(label="v5", arm="HEGEL_TREE", out_jsonl=str(tmp_path / "v5.jsonl"))
    row.update(options)
    path.write_text(json.dumps(dict(schema="arm-batch/1", entries=[row])))
    args = matrix._matrix_parser().parse_args(["--arm-batch-json", str(path)])
    (entry, (arm,)), = matrix._load_arm_batch(args)
    return matrix._policy_config(entry, arm)


def test_cli_and_batch_switches_round_trip_into_worker_settings(tmp_path):
    enabled = dict.fromkeys(_V5_OFF, True)
    parser = matrix._matrix_parser()
    defaults = parser.parse_args([])
    args = parser.parse_args(["--" + key.replace("_", "-") for key in enabled])
    legacy = matrix._policy_config(defaults, "HEGEL_TREE")
    assert all(getattr(defaults, name) is False for name in enabled)
    assert not legacy.keys() & enabled.keys()
    assert _batch(tmp_path, **_V5_OFF) == _batch(tmp_path) == legacy
    config = _batch(tmp_path, **enabled)
    assert config == matrix._policy_config(args, "HEGEL_TREE") == dict(legacy, **enabled)
    worker = matrix._tree_worker()
    ack = worker.handle(dict(cmd="reset", episode_id="v5", mode="contingency", config=config))
    assert ack["settings_digest"] == worker.executor.settings_digest
    assert all(worker.executor.settings[key] is True for key in enabled)
    assert not matrix._policy_config(args, "B0").keys() & enabled.keys()
    for arm in ("B0_emg", "B5", "G6"):
        other = matrix._policy_config(args, arm)
        assert other.keys() & enabled.keys() == {"enable_track_memory"}
        assert _batch(tmp_path, arm=arm, enable_track_memory=True) == other
        assert arms.UnifiedContingencyExecutor.from_reset_config(other).enable_track_memory
        with pytest.raises(ValueError, match="enable_v5_hidden_physics"):
            _batch(tmp_path, arm=arm, enable_v5_hidden_physics=True)


def _round_trip_trace_and_seal(config, ack, ticks, manifest):
    arm = config["arm"]
    run = dict(ack, config=config, decisions=ticks)
    recorded = json.loads(json.dumps(run))
    trace = matrix._trace(recorded["decisions"], arm, tree_sha256=ack["tree_sha256"],
                          settings_digest=ack["settings_digest"], causal_config=recorded["config"])
    assert [t.receipt.trace_digest for t in trace] == [t["receipt"]["trace_digest"] for t in ticks]
    expected = matrix._recorded_seal(arm, run, manifest).digest()
    assert matrix._recorded_seal(arm, recorded, manifest).digest() == expected
    return trace


def test_standalone_hidden_fallback_trace_and_recorded_seal(tmp_path):
    config = _tree_config(tmp_path, **asdict(_CONFIG), enable_v5_hidden_physics=True)
    arm = config["arm"]
    manifest = matrix.policy_seal(arm, config)
    worker = matrix._tree_worker()
    ack = worker.handle(dict(cmd="reset", episode_id="standalone", mode="contingency", config=config))
    observations = [_observation(tick=tick) for tick in range(30)]
    observations.extend((_approach(30, 24.27, speed=14.05, accel=-1.),
                         _approach(31, 23.57, speed=14., accel=0.),
                         _approach(32, 22.87, speed=13.81, accel=0., rears=(2.,)),
                         _observation(tick=33)))
    ticks = []
    for obs in observations:
        step = make_step(obs.decision_ns, obs.ego, list(obs.visible_front_tracks),
                         list(obs.visible_rear_tracks), [], [], [])
        offer = worker.handle(step)
        receipt = worker.handle(dict(cmd="feedback", applied=offer["u_selected"]))
        ticks.append(dict(observation=step, receipt=receipt, offered_trace=offer["trace_digest"]))
    trace = _round_trip_trace_and_seal(config, ack, ticks, manifest)
    assert all(t.receipt.u_selected.brake == 1. for t in trace[31:33])
    assert [t["receipt"]["phase"] for t in ticks[31:]] == ["PHYSICAL_FALLBACK"] * 2 + ["RECOVERING"]


def _assert_bank_scores(bank, receipt):
    for key in ("j_imm", "j_base", "j_000", "j_025", "j_050", "w_wait_full", *matrix.telemetry._WAIT_FIELDS):
        assert bank[key] == receipt[key], key


@pytest.mark.parametrize("speed,gap,start,contract", [
    (13., 29.8, 36, "dv3/y0/full"), (14.5, 34.2, 35, "dv2/y0/full"),
])
def test_feasible_degraded_stop_preserves_v42_initiation_and_replay(tmp_path, speed, gap, start, contract):
    reference = _ready_tree(tmp_path, action=_FIRM, **_V42)
    config = _tree_config(tmp_path, _FIRM, **asdict(_CONFIG), **_V5_FULL)
    worker = matrix._tree_worker()
    worker.handle(dict(cmd="reset", episode_id="mild", mode="contingency", config=config))
    ticks = []
    for tick in range(start + 1):
        obs = (_observation(tick=tick) if tick < 30 else
               _approach(tick, gap - speed * DT * (tick - 30), speed=speed, accel=0.))
        step = make_step(obs.decision_ns, obs.ego, list(obs.visible_front_tracks), [], [], [], [])
        offer = worker.handle(step)
        receipt = worker.handle(dict(cmd="feedback", applied=offer["u_selected"]))
        ticks.append(dict(observation=step, receipt=receipt, replay=tick >= 30, anchor=tick >= 30))
        if tick < 30:
            continue
        _step(reference, obs, base=Command(**receipt["u_base"]))
        e = worker.executor
        assert e.last_applied.gear == 0 and e._front_stop_decel() == 3.8
        degraded = e._verified_library(obs, _scene(obs))
        probe = evaluate_action_consistent_trigger(degraded, e.front_prior_score, mask=e._allowed_standard_ids())
        assert degraded.complete and probe.contract_id is not None
        assert any(r.delay_s == 0. and r.contract_id == probe.contract_id and r.continuation_mode == "STOP"
                   for r in degraded.evaluations)
        if tick == 31:
            assert probe.activate and not reference.trigger_activate
        assert e.snapshot == reference.snapshot and e._immediate == reference._immediate
        assert e._wait_decision == reference._wait_decision
        assert e.selected_contract_id == reference.selected_contract_id == (contract if tick == start else None)
    banks = list(matrix._bank_diagnostics(dict(config=config, ticks=ticks)))
    nominal = list(matrix._bank_diagnostics(dict(config=dict(config, **_V5_OFF), ticks=ticks)))
    for tick in range(30, start + 1):
        _assert_bank_scores(banks[tick], ticks[tick]["receipt"])
        assert banks[tick]["full_bank"] == nominal[tick]["full_bank"]


@pytest.mark.parametrize("gate,rearm,expected", [
    ("STANDARD", False, "dv3/y0/full"), ("STRICT", False, "dv8/y0/yield"), ("STRICT", True, "dv3/y0/full"),
])
def test_degraded_expansion_respects_nominal_activation_leaf_thresholds_and_rearm(tmp_path, gate, rearm, expected):
    config = _tree_config(tmp_path, dict(_FIRM, gate=gate), **asdict(_CONFIG), **_V5_FULL)
    worker = matrix._tree_worker()
    worker.handle(dict(cmd="reset", episode_id="gates", mode="contingency", config=config))
    ticks = []
    for tick in range(31):
        obs = _observation(tick=tick)
        if tick == 30:
            worker.executor._handoff_rearm_required = rearm
            obs = _approach(tick, 36.225, 3.85, speed=16.16, accel=.065)
        step = make_step(obs.decision_ns, obs.ego, list(obs.visible_front_tracks), [], [], [], [])
        offer = worker.handle(step)
        receipt = worker.handle(dict(cmd="feedback", applied=offer["u_selected"]))
        ticks.append(dict(observation=step, receipt=receipt, replay=tick == 30, anchor=tick == 30))
    e = worker.executor
    assert e._wait_decision.contract_id == expected
    assert e.selected_contract_id == (expected if gate == "STANDARD" else None)
    bank = list(matrix._bank_diagnostics(dict(config=config, ticks=ticks)))[-1]
    _assert_bank_scores(bank, receipt)
    assert {r["contract_id"] for r in bank["full_bank"]["evaluations"]} == set(e._immediate)


def _yield_approach_replay(tmp_path, initial_gap, last_tick, *, lagged_braking=False,
                           first_tick=58, speed=16., accel=0., action=_FIRM, physics=_CONFIG,
                           y=3.85, blocked=False):
    config = _tree_config(tmp_path, action, **asdict(physics), **_V5_FULL)
    manifest = matrix.policy_seal(config["arm"], config)
    worker = matrix._tree_worker()
    ack = worker.handle(dict(cmd="reset", episode_id="yield", mode="contingency", config=config))
    ticks = []
    gap = initial_gap
    for tick in range(last_tick + 1):
        if lagged_braking and tick > first_tick:
            # The speed change trails the last applied pedal by three ticks.
            accel = -3.8 * ticks[-4]["receipt"]["u_applied"]["brake"]
            gap -= DT * (speed + .5 * DT * accel)
            speed += DT * accel
        elif tick >= first_tick:
            gap = initial_gap - speed * DT * (tick - first_tick)
        obs = (_observation(tick=tick) if tick < first_tick else
               _approach(tick, gap, y, speed=speed, accel=accel, blocked=blocked))
        step = make_step(obs.decision_ns, obs.ego, list(obs.visible_front_tracks),
                         [], list(obs.visible_side_tracks), [], [])
        offer = worker.handle(step)
        receipt = worker.handle(dict(cmd="feedback", applied=offer["u_selected"]))
        replay = tick >= first_tick and (tick == first_tick or ticks[-1]["receipt"]["phase"] == "BASE")
        ticks.append(dict(observation=step, receipt=receipt, offered_trace=offer["trace_digest"],
                          replay=replay, anchor=replay))
    _round_trip_trace_and_seal(config, ack, ticks, manifest)
    banks = list(matrix._bank_diagnostics(dict(config=config, ticks=ticks)))
    for tick, bank in zip(ticks, banks, strict=True):
        if tick["replay"]:
            _assert_bank_scores(bank, tick["receipt"])
    return worker.executor, ticks, banks[first_tick]


@pytest.mark.parametrize("duration,tick,speed,gap,accel,stop_count", [
    ("FULL", 30, 13., 26., 0., 7), ("EARLY", 61, 16.16, 34.57, .065, 0),
])
def test_degraded_yield_requires_zero_stops_across_entire_grid_and_replay(
        tmp_path, duration, tick, speed, gap, accel, stop_count):
    action = dict(_FIRM, duration=duration)
    e, ticks, bank = _yield_approach_replay(
        tmp_path, gap, tick, first_tick=tick, speed=speed, accel=accel, action=action)
    obs = TrackSObservation.from_step(ticks[tick]["observation"])
    assert e._front_stop_decel() == 3.8
    degraded = e._verified_library(obs, _scene(obs), front_stop_decel=3.8)
    rows = [r for r in degraded.evaluations if r.delay_s == 0. and r.contract_id != lattice.BASE]
    assert degraded.complete and len(rows) == 68
    stops = {r.contract_id for r in rows if r.status == lattice.Feasibility.FEASIBLE
             and r.continuation_mode == "STOP"}
    assert len(stops) == stop_count and stops.isdisjoint(e._allowed_standard_ids())
    assert all(r.policy_id in degraded.pools[0.] for r in rows if r.contract_id in stops)
    assert {r["contract_id"] for r in bank["full_bank"]["evaluations"]} == set(e._immediate)
    if stop_count:
        assert all(key.endswith("/early") for key in stops)
        reference = _ready_tree(tmp_path, action=action, **_V42)
        _step(reference, obs, base=Command(**ticks[tick]["receipt"]["u_base"]))
        assert e.machine.phase == reference.machine.phase == ManeuverPhase.BASE
        assert e._wait_decision == reference._wait_decision and e._immediate == reference._immediate
    else:
        assert e.machine.phase == ManeuverPhase.PREPARING and e.selected_contract_id == "dv8/y0/yield"
        assert bank["best_immediate_masked_id"] == e.selected_contract_id


def test_side_vetoed_standard_stop_allows_yield_and_replays(tmp_path):
    e, ticks, bank = _yield_approach_replay(tmp_path, 31.7, 30, first_tick=30, y=2.4, blocked=True)
    obs = TrackSObservation.from_step(ticks[30]["observation"])
    degraded = e._verified_library(obs, _scene(obs), front_stop_decel=3.8)
    stop, = [r for r in degraded.evaluations if r.delay_s == 0. and r.contract_id != lattice.BASE
             and r.status == lattice.Feasibility.FEASIBLE and r.continuation_mode == "STOP"]
    assert degraded.complete and stop.contract_id == "dv3/y0.25/early"
    assert stop.policy_id not in degraded.pools[0.]
    assert e.machine.phase == ManeuverPhase.PREPARING and e.selected_contract_id == "dv8/y0/yield"
    assert bank["mask"] == [bank["best_immediate_masked_id"]] == [e.selected_contract_id]
    assert bank["j_imm_full"] == ticks[30]["receipt"]["j_imm_full"]
    assert stop.policy_id not in bank["full_bank"]["pools"]["0.0"]
    replay = {r["contract_id"]: r for r in bank["full_bank"]["evaluations"] if r["delay_s"] == 0.}
    assert replay.keys() == e._immediate.keys()
    for key, row in e._immediate.items():
        for field, value in row._asdict().items():
            assert replay[key][field] == matrix.telemetry._finite_row_value(value)


@pytest.mark.parametrize("speed,margin5,margin6", [(16.15, .39, 2.65), (16.16, .35, 2.61)])
def test_yield_reserve_waits_for_dv8_at_tick_61_and_replays(tmp_path, speed, margin5, margin6):
    # The EARLY leaf defers nominally, but has no degraded standard STOP.
    e, ticks, bank = _yield_approach_replay(tmp_path, 36.225, 81, first_tick=59, speed=speed, accel=.065,
                                            lagged_braking=True, action=dict(_FIRM, duration="EARLY"))
    assert e._front_stop_decel() == pytest.approx(3.8) and e.config.ego_delay_s == .3
    # At tick 59 only dv8 clears the reserve, but its gain is still too small to initiate.
    rows = {r["contract_id"]: r for r in bank["full_bank"]["evaluations"] if r["delay_s"] == 0.}
    assert not any(rows[q.contract_id]["status"] == "FEASIBLE" for q in lattice.GRID_V3)
    thin, robust = rows["dv6.5/y0/yield"], rows["dv8/y0/yield"]
    assert rows["dv4.5/y0/yield"]["front_margin"] < 0.
    assert rows["dv5.5/y0/yield"]["front_margin"] == pytest.approx(margin5, abs=.01)
    assert thin["front_margin"] == pytest.approx(margin6, abs=.01)
    assert thin["front_margin"] < 1.5 + e.config.ego_delay_s * 6.5
    assert robust["front_margin"] >= 1.5 + e.config.ego_delay_s * 8.
    assert bank["mask"] == [bank["best_immediate_masked_id"]] == ["dv8/y0/yield"]
    for tick in ticks[59:61]:
        receipt = tick["receipt"]
        assert receipt["vop_b0"] < .05 and receipt["selected_contract_id"] is None
    assert ticks[61]["receipt"]["vop_b0"] >= .05 and ticks[61]["receipt"]["phase"] == "PREPARING"
    assert all(t["receipt"]["selected_contract_id"] == "dv8/y0/yield" for t in ticks[61:])
    assert e.machine.phase == ManeuverPhase.COMMITTED and e.preparation.revision is None


def test_lagged_yield_stays_committed_through_tick_74_and_replays(tmp_path):
    # The EARLY leaf can wait nominally, while the degraded grid has no standard STOP.
    e, ticks, _ = _yield_approach_replay(tmp_path, 36.15, 74, lagged_braking=True,
                                         action=dict(_FIRM, duration="EARLY"),
                                         physics=replace(_CONFIG, ego_brake_mps2=6.5))
    # The earlier plateau supplies a full window of steady braking despite the lag.
    assert e._measured_brake_decel == pytest.approx(3.8) and e._front_stop_decel() == pytest.approx(3.8)
    for tick in ticks[59:]:
        assert tick["receipt"]["phase"] == "COMMITTED"
        assert tick["receipt"]["selected_contract_id"] == "dv6.5/y0/yield"
    # Lag adds feedback to the rising ramp. The jerk limit holds it just below full brake at tick 65.
    ramp = [3.8 * t["receipt"]["u_selected"]["brake"] for t in ticks[60:66]]
    assert ramp == pytest.approx([1.2975 + i * 10. * DT for i in range(6)])
    assert all(t["receipt"]["u_selected"]["brake"] == 1. for t in ticks[66:])


def test_yield_margin_prevents_two_tick_abort_and_replays_full_bank(tmp_path):
    options = dict(action=dict(_FIRM, duration="EARLY"), physics=replace(_CONFIG, ego_brake_mps2=6.5))
    with patch.dict("os.environ", HC_REQUIRE_NATIVE_BACKEND="0"), use_lattice_backend("python_reference"):
        _, reference, reference_bank = _yield_approach_replay(tmp_path, 35., 60, **options)
    with patch.dict("os.environ", HC_REQUIRE_NATIVE_BACKEND="1"), use_lattice_backend("c99_lattice_v1"):
        e, ticks, bank = _yield_approach_replay(tmp_path, 35., 60, **options)
    for tick in reference + ticks:
        tick["receipt"].pop("plan_ms")
    assert ticks == reference and bank == reference_bank
    first = ticks[58]["receipt"]
    rows = {r["contract_id"]: r for r in bank["full_bank"]["evaluations"] if r["delay_s"] == 0.}
    thin, robust = rows["dv5.5/y0/yield"], rows["dv8/y0/yield"]
    assert thin["front_margin"] == pytest.approx(.136, abs=.001)
    assert rows["dv6.5/y0/yield"]["front_margin"] == pytest.approx(2.389, abs=.001)
    assert bank["mask"] == ["dv8/y0/yield"]
    now = bank["full_bank"]["pools"]["0.0"]
    assert now[thin["policy_id"]] == first["j_imm_full"] > first["j_imm"] == now[robust["policy_id"]]
    assert first["selected_contract_id"] == robust["contract_id"]
    assert [t["receipt"]["phase"] for t in ticks[58:]] == ["PREPARING", "COMMITTED", "COMMITTED"]
    assert e._physical_checks["front_ok"] and e.preparation.revision is None
    assert thin["reveal_time"] == robust["reveal_time"]
    old = lattice.PreventiveContract(thin["contract_id"], 5.5, 0., 1.)
    for tick in (59, 60):
        scene = e._decision_scene(TrackSObservation.from_step(ticks[tick]["observation"]), None, owned=True)
        assert lattice.committed_front_contact(
            scene, old, (tick - 58)*DT, 0., 0., e.preparation.override_s,
            conditional_recovery=True, front_stop_decel=3.8) is (tick == 60)


@pytest.mark.parametrize("duration,speed,gap", [("EARLY", 15., 29.), ("FULL", 16., 35.9045)])
def test_same_approach_in_healthy_gear_keeps_v42_standard_decisions(tmp_path, duration, speed, gap):
    action = dict(_FIRM, duration=duration)
    previous = _ready_tree(tmp_path, action=action, **_V42)
    current = _ready_tree(tmp_path, action=action, **_V5_FULL)
    base = replace(_BASE, gear=1)
    for e in (previous, current):
        e.last_applied = base
    for tick in (30, 31, 32):
        obs = _approach(tick, gap - speed * DT * (tick - 30), 3.85, speed=speed, accel=0.)
        before, after = (_step(e, obs, base=base) for e in (previous, current))
        assert current._front_stop_decel() is None
        assert current.selected_contract_id == previous.selected_contract_id == f"dv2/y0/{duration.lower()}"
        assert current._immediate == previous._immediate and current.telemetry() == previous.telemetry()
        # The trace digest binds the different reset flags.
        assert replace(after, trace_digest=before.trace_digest) == before


def test_buffered_yield_can_later_revise_and_replay(tmp_path):
    e, ticks, bank = _yield_approach_replay(tmp_path, 36.15, 70, action=dict(_FIRM, duration="EARLY"),
                                            physics=replace(_CONFIG, ego_brake_mps2=6.5))
    assert "dv6.5/y0/yield" in bank["mask"]
    assert ticks[58]["receipt"]["selected_contract_id"] == "dv6.5/y0/yield"
    assert e.revision_applied and e.selected_contract_id == "dv8/y0/yield"
    assert e.machine.phase == ManeuverPhase.COMMITTED and e._physical_checks["front_ok"]


def test_all_flags_replay_latched_guard_exit_and_diagnostic_bank(tmp_path):
    config = _tree_config(tmp_path, **asdict(_CONFIG), **dict.fromkeys(_V5_OFF, True))
    config["leaf_support"]["leaves"][""].update(
        dimensions=["stop_margin_mm"], center=[0.], covariance=[[4000.**2]])

    def replay():
        worker = matrix._tree_worker()
        ack = worker.handle(dict(cmd="reset", episode_id="combined", mode="contingency", config=config))
        ticks = []
        for tick in range(40):
            obs = _observation(tick=tick)
            if tick == 29:
                obs = _observation(tick=tick, speed_mps=15.71)
            elif tick == 30:
                obs = _approach(tick)
            elif tick == 31:
                obs = _approach(tick, 18., speed=13., accel=0., rears=(.5,))
            elif tick in (32, 36):
                obs = _approach(tick, 26., speed=7., accel=0.)
            elif tick in (33, 34, 35, 37):
                obs = _approach(tick, y=3.2, accel=0.)
            elif tick == 38:
                obs = _observation(_track("pedestrian", 3.3, -1.38, 2.4), tick=tick)
            step = make_step(obs.decision_ns, obs.ego, list(obs.visible_front_tracks),
                             list(obs.visible_rear_tracks), [], [], [])
            offer = worker.handle(step)
            # Steady gear-1 braking before the anchor supplies the 4.2 m/s² estimate.
            applied = asdict(Command(0., 0., 1., gear=1)) if 23 <= tick <= 29 else offer["u_selected"]
            receipt = worker.handle(dict(cmd="feedback", applied=applied))
            if tick == 30:
                assert worker.executor._measured_brake_decel == pytest.approx(4.2)
            ticks.append(dict(observation=step, receipt=receipt, offered_trace=offer["trace_digest"],
                              anchor=tick >= 30, replay=tick >= 30))
        trace = _round_trip_trace_and_seal(config, ack, ticks, matrix.policy_seal(config["arm"], config))
        return trace, ticks

    with patch.dict("os.environ", HC_REQUIRE_NATIVE_BACKEND="0"), use_lattice_backend("python_reference"):
        reference, _ = replay()
    with patch.dict("os.environ", HC_REQUIRE_NATIVE_BACKEND="1"), use_lattice_backend("c99_lattice_v1"):
        trace, ticks = replay()
    assert trace == reference
    assert ticks[30]["receipt"]["selected_contract_id"] == "dv4.5/y0/yield"
    denied = ticks[36]["receipt"]
    assert denied["trigger_reason"] == "locus_latched" and matrix._unsupported_request(denied)
    with pytest.raises(ValueError, match="unsupported leaf"):
        matrix._unsupported_request(dict(denied, trigger_activate=True))
    assert ticks[39]["receipt"]["u_selected"]["brake"] == 1.
    banks = list(matrix._bank_diagnostics(dict(config=config, ticks=ticks)))
    replayed_ids = {row["contract_id"] for row in banks[30]["full_bank"]["evaluations"]}
    assert {q.contract_id for q in lattice.GRID_V3} | {"dv4.5/y0/yield"} <= replayed_ids
    for tick, bank in zip(ticks[30:39], banks[30:39], strict=True):
        for key in ("j_base", "j_000", "j_025", "j_050"):
            assert bank[key] == tick["receipt"][key]


@pytest.mark.parametrize("switch", ["enable_v5_locus_latch", "enable_protective_handoff"])
def test_owned_diagnostic_replay_upgrades_legacy_geometry_like_worker(tmp_path, switch):
    config = _tree_config(tmp_path, **asdict(_CONFIG), **{switch: True})
    config["lane_verifier_version"] = "legacy"
    worker = matrix._tree_worker()
    worker.handle(dict(cmd="reset", episode_id="measured", mode="contingency", config=config))
    observations = [_observation(tick=tick) for tick in range(30)]
    observations.extend((_approach(30, 25., speed=13., accel=0.),
                         _approach(31, 22., speed=13., accel=0., lateral_offset_m=.85)))
    ticks = []
    for obs in observations:
        step = make_step(obs.decision_ns, obs.ego, list(obs.visible_front_tracks), [], [], [], [])
        offer = worker.handle(step)
        receipt = worker.handle(dict(cmd="feedback", applied=offer["u_selected"]))
        ticks.append(dict(observation=step, receipt=receipt))
    assert ticks[30]["receipt"]["phase"] == "PREPARING"
    assert receipt["phase"] == "PHYSICAL_FALLBACK"
    # Omit worker scores to exercise reconstruction. A recorded score
    # would take precedence and could hide a mismatched diagnostic bank.
    scores = {k: receipt.pop(k) for k in ("j_base", "j_000", "j_025", "j_050")}
    expected = {k: r.status.value for k, r in worker.executor._immediate.items()}
    manifest = dict.fromkeys(matrix.telemetry.JOIN_KEYS, "measured")
    run = dict(config=config, decisions=ticks)
    row = matrix._decision_records(manifest, run, baseline=None, worker_python=None)[-1]
    assert {k: row[k] for k in scores} == scores
    assert {r["contract_id"]: r["status"] for r in row["full_bank"]["evaluations"]
            if r["delay_s"] == 0.} == expected


@pytest.mark.parametrize("name", _V5_OFF)
def test_non_boolean_switches_rejected_by_batch_policy_and_executor(tmp_path, name):
    args = matrix._matrix_parser().parse_args([])
    for value in (None, 0, 1, "true"):
        with pytest.raises(ValueError, match=name):
            _batch(tmp_path, **{name: value})
        setattr(args, name, value)
        with pytest.raises(ValueError, match=name):
            matrix._policy_config(args, "HEGEL_TREE")
        with pytest.raises(ValueError, match=name):
            arms.UnifiedContingencyExecutor.from_reset_config(dict(arm="HEGEL_TREE", **{name: value}))
