"""Opt-in V5.2 persistent crossing checks and safe recovery previews."""
from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hegel_contingency import contingency_arms as arms, lattice, revision_verifier as rv
from hegel_contingency.contracts import Command
from hegel_contingency.guard import ManeuverPhase
from hegel_contingency.ipc_protocol import make_step
from hegel_contingency.track_s import DT

import test_v5_controller_mechanisms as v5


@pytest.mark.parametrize("name", ["enable_v52_arrival_window", "enable_v52_early_handback"])
def test_switch_cli_batch_reset_and_seal(tmp_path, name):
    matrix = v5.matrix
    parser = matrix._matrix_parser()
    factory = arms.UnifiedContingencyExecutor.from_reset_config
    legacy = v5._batch(tmp_path)
    assert getattr(parser.parse_args([]), name) is False
    assert name not in legacy and v5._batch(tmp_path, **{name: False}) == legacy
    assert factory(legacy).settings_digest == factory(dict(legacy, **{name: False})).settings_digest
    flag = "--" + name.replace("_", "-")
    args = parser.parse_args([flag])
    enabled = matrix._policy_config(args, "HEGEL_TREE")
    assert enabled[name] is True and enabled == v5._batch(tmp_path, **{name: True})
    assert name not in matrix._policy_config(args, "G6")
    with pytest.raises(SystemExit):
        matrix.main([flag, "--arms", "G6", "--out-jsonl", str(tmp_path / "unused.jsonl")])
    with pytest.raises(ValueError, match=name):
        v5._batch(tmp_path, arm="G6", **{name: True})
    with pytest.raises(ValueError, match=name):
        factory(dict(arm="G6", **{name: True}))
    for bad in (None, 0, 1, "true"):
        with pytest.raises(ValueError, match=name):
            v5._batch(tmp_path, **{name: bad})
        with pytest.raises(ValueError, match=name):
            factory(dict(legacy, **{name: bad}))
        with pytest.raises(ValueError, match=name):
            matrix.policy_seal("HEGEL_TREE", dict(enabled, **{name: bad}))
    worker = matrix._tree_worker()
    ack = worker.handle(dict(cmd="reset", episode_id="v52", mode="contingency", config=enabled))
    executor = worker.executor
    assert ack[name] is executor.authority_settings()[name] is executor.settings[name] is True
    assert ack["settings_digest"] == executor.settings_digest != factory(legacy).settings_digest
    with pytest.raises(ValueError, match="incompatible"):
        factory(legacy).restore_state(executor.snapshot_state())
    manifest = matrix.policy_seal("HEGEL_TREE", enabled)
    assert manifest["settings"][name] is True and "locus_arrival.py" in manifest["sources"]
    run = dict(ack, config=enabled)
    matrix._recorded_seal("HEGEL_TREE", run, manifest)
    with pytest.raises(ValueError, match="manifest"):
        matrix._recorded_seal("HEGEL_TREE", dict(run, **{name: False}), manifest)


def test_causal_prefix_reconstructs_non_anchor_locus_and_feedback(tmp_path):
    matrix = v5.matrix
    config = v5._tree_config(tmp_path, **asdict(v5._CONFIG), **v5._V5_FULL,
                             enable_v52_shared_profile=True, enable_v52_arrival_window=True,
                             enable_v52_early_handback=True)
    worker = matrix._tree_worker()
    ack = {}
    matrix._reset_policy(SimpleNamespace(request=worker.handle), ack, "contingency", config)
    assert ack["enable_v52_arrival_window"] and ack["enable_v52_early_handback"]
    ticks = []
    for tick in range(15):
        tracks = []
        if tick == 7:
            tracks.append(v5._track("occluder", 37., 3.85))
        elif tick == 14:
            tracks.append(v5._track("vehicle", 44., 0., 13.))
        step = make_step(tick * 50_000_000, v5._observation().ego, tracks, [], [], [], [])
        offer = worker.handle(step)
        receipt = worker.handle(dict(cmd="feedback", applied=offer["u_selected"]))
        ticks.append(dict(observation=step, receipt=receipt, offered_trace=offer["trace_digest"],
                          replay=tick == 14, anchor=tick == 14))
    expected = worker.executor._arrival_state
    assert expected.loci and expected.history
    manifest = matrix.policy_seal("HEGEL_TREE", config)
    v5._round_trip_trace_and_seal(config, ack, ticks, manifest)
    # An anchor-only reconstruction would have lost the stationary occluder.
    with patch.object(matrix, "_geometry_bank", wraps=matrix._geometry_bank) as replay:
        banks = list(matrix._bank_diagnostics(dict(config=config, ticks=ticks)))
    assert replay.call_count == 1 and banks[-1]["full_bank"]
    assert replay.call_args.args[0]._arrival_state == expected


def _advance_locus(state, tick, *tracks, speed=10., accel=0., fresh=True, **geometry):
    obs = v5._observation(*tracks, tick=tick, speed_mps=speed, accel_mps2=accel, **geometry)
    if not fresh:
        obs = replace(obs, packets=tuple(p for p in obs.packets if p.sensor != "front"))
    return state.advance(obs, arms._ego_envelope(obs.ego, v5._CONFIG, "actual_v1"))


def _contained(state, tick, *tracks, speed, fresh=True, rho=.30, **geometry):
    obs = v5._observation(*tracks, tick=tick, speed_mps=speed, **geometry)
    if not fresh:
        obs = replace(obs, packets=tuple(p for p in obs.packets if p.sensor != "front"))
    ego = replace(arms._ego_envelope(obs.ego, v5._CONFIG, "actual_v1"), rho=rho)
    return state.advance(obs, ego, age_containment=True)


@pytest.mark.parametrize("delay_ticks", [0, 3, 6])
@pytest.mark.parametrize("sign", [-1, 1])
def test_r8_delayed_approach_contains_both_faces_and_unseen_motion(delay_ticks, sign):
    """Deliver the old range at the decision clock, including the repeated first frame."""
    from hegel_contingency.locus_arrival import ArrivalState

    states = [ArrivalState(), ArrivalState()]
    positions = [0.]
    velocities = []
    for tick in range(119):
        speed = 15. - min(max(tick - 45, 0), 40) * .15 + max(0, tick - 85) * .05
        if tick:
            positions.append(positions[-1] + .5 * (speed + velocities[-1]) * DT)
        velocities.append(speed)
        acquisition = max(0, tick - delay_ticks)
        captured_gap = 91. - positions[acquisition]
        tracks = [v5._track("occluder", captured_gap, sign * 3.5)]
        fresh = tick not in (84, 85, 109)
        if tick in (86, 110):  # Fresh but empty, with no coverage information.
            tracks = []
        states = [_contained(s, tick, *tracks, speed=speed, fresh=fresh, rho=rho)
                  for s, rho in zip(states, (0., .30), strict=True)]
        assert states[0] == states[1]
        state = states[0]
        box, = state.loci
        assert box.locus_uid == "0/0" and not state.retirements
        if fresh and tracks:
            last_seen = tick
            last_bound = state.measurement_age_bound_s
            assert delay_ticks in {lag for lag, _, _ in box.lag_ranges}
            if 7 <= tick < 84:
                assert last_bound == pytest.approx(delay_ticks * DT)
        assert state.measurement_age_bound_s == pytest.approx(last_bound + DT * (tick - last_seen))
        near = 2.25 + 91. - positions[-1]
        assert box.s_near <= near <= box.s_far - 6.
        sweeps = state.hidden_sweeps()
        assert {abs(s.v_y) for s in sweeps} == {1.5, 2.8, 3.2}
        for sweep in sweeps:
            # The measured separation between visible faces at first
            # emergence reaches 7.78 m, beyond the nominal 7.30 m endpoint.
            assert sweep.s_lo <= near + 6.5 < near + 7.8 <= sweep.s_hi
            elapsed = DT * (tick - max(0, last_seen - delay_ticks))
            for start in (3.5, 4.5):
                centre = sign * start + sweep.v_y * elapsed
                assert sweep.y_lo <= centre - .4 and centre + .4 <= sweep.y_hi


@pytest.mark.parametrize("delay_ticks", [0, 3, 6])
def test_r8_late_first_detection_reduces_age_only_with_odometry_evidence(delay_ticks):
    from hegel_contingency.locus_arrival import ArrivalState

    state = ArrivalState()
    positions = [0.]
    previous = 15.
    for tick in range(70):
        speed = 15. - .2 * max(0, tick - 32)
        if tick:
            positions.append(positions[-1] + .5 * (speed + previous) * DT)
        previous = speed
        front = [] if tick < 20 else [v5._track("occluder", 80. - positions[tick - delay_ticks], 3.5)]
        state = _contained(state, tick, *front, speed=speed)
        if tick < 20:
            continue
        box, = state.loci
        possible = [lag for lag, _, _ in box.lag_ranges]
        assert delay_ticks in possible
        assert box.s_near <= 82.25 - positions[-1] <= box.s_far - 6.
        if tick <= 32:  # Constant-speed range steps are identical for every lag.
            assert possible == list(range(7))
            assert state.measurement_age_bound_s == .30
    assert possible == [delay_ticks]
    assert state.measurement_age_bound_s == pytest.approx(delay_ticks * DT)


def test_r8_inconsistent_step_reopens_full_age_interval_without_losing_locus():
    from hegel_contingency.locus_arrival import ArrivalState

    state = ArrivalState()
    for tick in range(10):
        state = _contained(state, tick, v5._track("occluder", 24. - .5 * tick, 3.5), speed=10.)
    assert state.measurement_age_bound_s == 0.
    old, = state.loci
    # A sudden repeat after a live stream contradicts the zero-lag fit.
    changed = _contained(state, 10, v5._track("occluder", 19.5, 3.5), speed=10.)
    current, = changed.loci
    assert changed.measurement_age_bound_s == .30
    assert old.locus_uid == current.locus_uid and not changed.retirements
    assert current.s_near <= 2.25 + 19.5 - 3. < old.s_near - .5
    assert current.s_far >= 2.25 + 19.5 + 6. > old.s_far - .5


def test_r8_empty_and_censored_scans_retain_shadow_until_rear_clears():
    from hegel_contingency.locus_arrival import ArrivalState

    state = ArrivalState()
    for tick in range(38):
        tracks = [v5._track("occluder", max(0., 5. - .5 * tick), 3.5)] if tick <= 11 else []
        state = _contained(state, tick, *tracks, speed=10.)
        if tick < 35:
            assert len(state.hidden_sweeps()) == 3 and not state.retirements
        elif tick == 35:
            assert state.retirements == (("0/0", "physical_clearance"),)
        else:
            assert not state.loci and not state.retirements


def test_r8_informative_negative_requires_observable_sector_and_positive_return():
    from hegel_contingency.locus_arrival import ArrivalState

    state = ArrivalState()
    geometry = dict(ego_half_length_m=3.75)
    for tick in range(73):
        tracks = [v5._track("occluder", .35, 2.4)] if tick <= 6 else []
        state = _contained(state, tick, *tracks, speed=2. if tick <= 65 else 0., **geometry)
        assert state.hidden_sweeps() and not state.retirements
    # The camera is past the far face. The entire remaining crossing is
    # inside its sector and a more distant return confirms a working scan.
    far = v5._track("vehicle", 26., 0.)
    clear = _contained(state, 73, far, speed=0., **geometry)
    assert clear.retirements == (("0/0", "informative_negative"),)
    assert not clear.hidden_sweeps() and clear.solids == state.solids
    for other in (_contained(state, 73, speed=0., **geometry),
                  _contained(state, 73, far, speed=0., fresh=False, **geometry),
                  _contained(state, 73, far, speed=0., relative_heading_rad=.2, **geometry),
                  _contained(state, 73, far, v5._track("pedestrian", 2., 0.), speed=0., **geometry)):
        assert other.hidden_sweeps() and not other.retirements


@pytest.mark.parametrize("yaw", [0., .4])
def test_locus_survives_dropout_and_censored_zero_until_rear_clears(yaw):
    from hegel_contingency.locus_arrival import ArrivalState

    geometry = dict(ego_box_yaw_rad=yaw, relative_heading_rad=yaw)
    state = _advance_locus(ArrivalState(), 0, v5._track("occluder", 5., 3.5), **geometry)
    initial, = state.loci
    for tick in range(1, 7):
        # Neither an unrelated visible actor nor four empty frames prove clearance.
        front = [v5._track("vehicle", 30., 0., 12.)] if tick == 1 else []
        state = _advance_locus(state, tick, *front, **geometry)
        locus, = state.loci
        assert locus.last_seen_ns == 0
        assert (locus.s_near, locus.s_far) == pytest.approx(
            (initial.s_near - .5*tick, initial.s_far - .5*tick))
    for tick in range(7, 12):
        track = v5._track("occluder", max(0., 5. - .5*tick), 3.25)
        state = _advance_locus(state, tick, track, lateral_offset_m=.25, **geometry)
        locus, = state.loci
        assert (locus.y_lo, locus.y_hi) == (2.5, 4.5)
        assert locus.first_seen_ns == 0 and locus.last_seen_ns == tick * 50_000_000
        assert locus.gap_censored is (tick >= 10)
        assert locus.s_far == pytest.approx(initial.s_far - .5*tick)
    # The parked box has passed before the pedestrian's last possible
    # footprint. Heading and box rotation extend the padded rear overhang.
    for tick in range(12, 40):
        state = _advance_locus(state, tick, **geometry)
        if not state.loci:
            break
        assert state.loci[0].last_seen_ns == 550_000_000
    # Initial farthest face at 14.6 m, padded rear at -2.35 or -3.205 m.
    assert tick == (36 if yaw else 34)
    assert not state.solids and not state.hidden_sweeps()


def test_stationary_association_uses_lane_side_and_longitudinal_interval():
    from hegel_contingency.locus_arrival import ArrivalState

    state = _advance_locus(ArrivalState(), 0, v5._track("occluder", 17., 3.5))
    state = _advance_locus(state, 1, v5._track("occluder", 16.5, -3.5),
                           v5._track("occluder", 16.5, 3.5), v5._track("occluder", 28., 3.5))
    state = _advance_locus(state, 2, v5._track("occluder", 27.5, 3.5), v5._track("occluder", 16., -3.5))
    assert len(state.loci) == 3
    near, opposite, far = sorted(state.loci, key=lambda x: (x.s_far, -x.sign))
    assert near.first_seen_ns == 0 and near.last_seen_ns == 50_000_000
    assert opposite.sign == -1 and near.sign == far.sign == 1
    assert opposite.first_seen_ns == far.first_seen_ns == 50_000_000
    assert opposite.last_seen_ns == far.last_seen_ns == 100_000_000


@pytest.mark.parametrize("speed,accel", [(9., 0.), (14., -3.8), (16., 1.6)])
@pytest.mark.parametrize("rho,age", [(.15, .05), (.20, 0.), (.30, 0.), (.5, 0.)])
def test_global_observation_age_uses_past_travel_once(speed, accel, rho, age):
    from hegel_contingency.locus_arrival import ArrivalState, OBSERVATION_AGE_S

    assert OBSERVATION_AGE_S == (0., .30)
    state = ArrivalState()
    for tick in range(6):
        state = _advance_locus(state, tick, speed=speed - (6 - tick)*DT*accel, accel=accel)
    obs = v5._observation(v5._track("occluder", 25., 3.5), tick=6, speed_mps=speed, accel_mps2=accel)
    ego = arms._ego_envelope(obs.ego, v5._CONFIG, "actual_v1")
    current = state.advance(obs, replace(ego, rho=rho))
    travel = .30*speed - .5*accel*.30**2
    assert len(current.history) == 6 and current.age_distance_m == pytest.approx(travel)
    locus, = current.loci
    assert locus.excess_age_s == pytest.approx(age)
    excess = age*speed - .5*accel*age**2
    assert locus.s_near == pytest.approx(2.25 + 25. - excess - .05)
    assert locus.s_far == pytest.approx(2.25 + 25. + 5.5 + .05)
    for sweep in current.hidden_sweeps():
        assert sweep.y_lo == pytest.approx(4.1 + sweep.v_y*age)
    coast = _advance_locus(current, 7, speed=speed, fresh=False)
    assert coast.loci[0].s_near == pytest.approx(locus.s_near - DT*speed)
    for sweep in coast.hidden_sweeps():
        assert sweep.y_lo == pytest.approx(4.1 + sweep.v_y*(age + DT))


@pytest.mark.parametrize("catch_up", [False, True])
def test_repeated_startup_cannot_pull_live_crossing_a_delay_closer(catch_up):
    from hegel_contingency.locus_arrival import ArrivalState

    state = ArrivalState()
    for tick in range(12):
        elapsed = tick if catch_up and tick >= 6 else max(0, tick - 6)
        gap = 37. - 16.*DT*elapsed
        state = _advance_locus(state, tick, v5._track("occluder", gap, 3.5), speed=16.)
        locus, = state.loci
        assert locus.first_seen_ns == 0 and locus.last_seen_ns == tick * 50_000_000
        assert (locus.s_near, locus.s_far) == pytest.approx((2.25 + gap - .05, 2.25 + gap + 5.55))
        assert all(o.s_lo == pytest.approx(2.25 + gap + 6.45) for o in state.hidden_sweeps())


@pytest.mark.parametrize("sign", [-1, 1])
def test_hidden_crossing_age_grows_only_during_front_dropout(sign):
    from hegel_contingency.locus_arrival import ArrivalState

    track = v5._track("occluder", 24., 3.5*sign)
    first = _advance_locus(ArrivalState(), 10, track, speed=0.)
    again = _advance_locus(first, 11, speed=0., fresh=False)
    assert first.loci[0].onset_ns == again.loci[0].onset_ns == 200_000_000
    assert again.loci[0].last_clear_ns == 500_000_000
    bank = first.hidden_sweeps()
    assert {abs(o.v_y) for o in bank} == {1.5, 2.8, 3.2}
    width = first.loci[0].s_far - first.loci[0].s_near - 5.5
    for old, new in zip(bank, again.hidden_sweeps(), strict=True):
        assert sign * old.v_y < 0.
        # Remove range and onset uncertainty to recover the physical footprint.
        assert old.s_hi - old.s_lo - width == pytest.approx(.8)
        assert old.y_hi - old.y_lo - .30*abs(old.v_y) == pytest.approx(.8)
        leading = "y_lo" if sign > 0 else "y_hi"
        assert getattr(new, leading) - getattr(old, leading) == pytest.approx(old.v_y * DT)
    # An indefinite hold cannot grow the past sweep without bound or
    # declare the still-occluded lane empty when the oldest start exits.
    held = _advance_locus(again, 300, speed=0., fresh=False)
    assert held.hidden_sweeps() == _advance_locus(held, 5000, speed=0., fresh=False).hidden_sweeps()
    assert all(o.y_lo < 0. < o.y_hi for o in held.hidden_sweeps())
    # A fresh scan of the open lane bounds motion again, even without a van detection.
    assert _advance_locus(held, 301, speed=0.).hidden_sweeps() == bank


@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("sign", [-1, 1])
def test_fresh_scans_keep_positive_entry_and_retire_shadow_before_solid(sign, early):
    e = _executor(enable_v52_early_handback=early)
    for tick in range(71):
        tracks = [v5._track("occluder", 35. - .5*tick, sign*3.5)]
        obs = v5._observation(*tracks, tick=tick, speed_mps=10.)
        e._update_arrival_locus(obs)
        locus, = e._arrival_state.loci
        assert locus.first_seen_ns == 0 and locus.last_clear_ns == obs.decision_ns
        sweeps = e._hidden_sweeps()
        assert {abs(o.v_y) for o in sweeps} == {1.5, 2.8, 3.2}
        for o in sweeps:
            lead = o.y_lo if sign > 0 else -o.y_hi
            assert lead == pytest.approx(4.1)
            assert (lead - 1.05) / abs(o.v_y) > 0.

    # The near face is alongside. A real dropout cannot certify clearance,
    # even if ego motion carries the padded bumper beyond the far face.
    rear, front, _, _ = rv.front_box_bounds(arms._ego_envelope(obs.ego, v5._CONFIG, "actual_v1"))
    assert locus.s_near <= front < locus.s_far
    stale = _advance_locus(e._arrival_state, 81, fresh=False)
    assert stale.loci[0].s_far <= front
    assert stale.hidden_sweeps() and not stale.loci[0].occlusion_cleared
    for tick in range(71, 92):
        e._update_arrival_locus(v5._observation(tick=tick, speed_mps=10.))
        state = e._arrival_state
        assert state.loci[0].occlusion_cleared and e._hidden_sweeps() == ()
        assert bool(state.solids) == (state.loci[0].s_far >= rear) == (tick < 91)


def test_censored_occluder_clears_when_padded_bumper_reaches_far_face():
    from hegel_contingency.locus_arrival import ArrivalState

    state = ArrivalState()
    for tick in range(13):
        track = v5._track("occluder", max(0., .5 - .5*tick), 3.5)
        state = _advance_locus(state, tick, track, ego_half_length_m=2.75)
        box, = state.loci
        assert box.s_far == pytest.approx(8.8 - .5*tick)
        assert box.occlusion_cleared is (tick == 12)
        assert bool(state.hidden_sweeps()) is (tick < 12)
    assert box.gap_censored and state.solids


def test_repeated_startup_allows_extended_yield_with_arrival_windows():
    e = _executor(enable_v52_early_handback=False)
    for tick, gap in enumerate([37. + 16.*DT] * 6 + [37.]):
        obs = v5._approach(tick, gap, 3.5, speed=16., accel=0.)
        e._update_arrival_locus(obs)
    scene = e._protection_scene(obs, v5._scene(obs))
    assert scene.ego.rho == .30 and e.last_applied.gear == 0
    sweeps = e._hidden_sweeps()
    assert len(sweeps) == 3 and all(o.s_lo == pytest.approx(scene.obstacle.s_lo - .05) for o in sweeps)
    yields = tuple(lattice.PreventiveContract(f"dv{dv:g}/y0/yield", dv, 0., 1.) for dv in (5.5, 6.5, 8.))
    grid = (lattice.GRID[0], *yields)
    backward = lattice.evaluate_backward_library(scene, grid, (0.,), **e._library_physics())
    forward = lattice.evaluate_forward_library(scene, grid, (0.,), **e._library_physics())
    assert backward[0].reason == forward[0].reason == "front"
    for b, f in zip(backward[1:], forward[1:], strict=True):
        assert b.reason == f.reason == "verified" and b.front_margin > 0.
        assert abs(b.front_margin - f.front_margin) < 1.e-12


@pytest.mark.parametrize("verify", [lattice.evaluate_backward_library, lattice.evaluate_forward_library])
@pytest.mark.parametrize("tracking,stop_margin", [(.10, 1.556421875), (.15, 1.51748046875)])
def test_disconnected_arrival_actions_and_no_acceleration_credit(verify, tracking, stop_margin):
    # With .10 m tracking error the car overlaps from 3.25 through 4.0625 s.
    # The default .15 m bound extends that overlap by .05 / 8 seconds.
    # The 2.5 s brake adds 8*(2.5 - (8/3.8 + .38))/2 m of travel at both exits.
    # The 3.2 m/s pedestrian has a separate, slightly later exit.
    ego = lattice.KinematicEnvelope(v0=16., lane_verifier_version="actual_v1", lateral_tracking_margin_m=tracking)
    car = lattice.CorridorObstacle(46., 48., 1., 5.5, t_onset=3.25, v_y=-8.)
    ped = lattice.CorridorObstacle(46.6, 47.4, 2.1, 2.9, t_onset=2.90, v_y=-3.2)
    scene = lattice.SceneGeometry(ego, car, occluder=lattice.OccluderBox(40.1, 45.6, 2.7, 4.7))
    grid = (lattice.GRID[0], next(q for q in lattice.GRID_V3 if q.contract_id == "dv3/y0/full"),
            lattice.PreventiveContract("dv8/y0/yield", 8., 0., 1.))
    options = dict(conditional_recovery=True, use_executable_profile=True, front_stop_decel=3.8,
                   hidden_sweeps=(ped, car))
    clear, trap, stop = verify(scene, grid, (0.,), **options)
    assert clear.reason == stop.reason == "verified" and trap.reason == "front"
    assert clear.front_margin == pytest.approx(16. * 3.25 - 48. - 2.35)
    assert trap.front_margin == pytest.approx(-4.35)
    assert stop.continuation_mode == "STOP" and stop.front_margin == pytest.approx(stop_margin)
    owned = arms._Preparation(grid[-1], 0, 16., 0., 0.)
    _, _, (margin, _, _) = rv._owned_motion(scene, owned, 0., extra_front_obstacles=(), **options)
    assert stop.front_margin == pytest.approx(margin, abs=1.e-10)
    if verify is lattice.evaluate_backward_library:
        assert len(clear.speed_intervals) == len(stop.speed_intervals) == 2
        assert clear.speed_intervals[1][0] < ego.v0 < stop.speed_intervals[0][1]
    for q, contact in zip(grid, (False, True, False), strict=True):
        prep = arms._Preparation(q, 0, 16., 0., 0.)
        assert rv.revised_front_contact(scene, prep, 0., **options) is contact
    for acceleration, allow in ((.1, True), (0., False)):
        current = replace(scene, ego=replace(ego, a0=acceleration))
        rows = verify(current, grid, (0.,), allow_hidden_rolling=allow, **options)
        assert rows[0].reason == "front" and rows[2].reason == "verified"
        prep = arms._Preparation(grid[0], 0, 16., acceleration, 0.)
        assert rv.revised_front_contact(current, prep, 0., allow_hidden_rolling=allow, **options)


def test_earlier_owned_stop_applies_to_every_hidden_sweep_only():
    first = lattice.CorridorObstacle(20., 21., -.4, .4, t_onset=1.)
    second = replace(first, s_lo=22., s_hi=23.)
    scene = lattice.SceneGeometry(lattice.KinematicEnvelope(v0=12.), first,
                                  occluder=lattice.OccluderBox(1., 5., 3., 5.))
    prep = arms._Preparation(lattice.GRID[0], 0, 12., 0., 0., override_s=.1)
    options = dict(hidden_sweeps=(first, second), allow_hidden_rolling=False)
    # The admitted hidden STOP at 0.1 s travels 13.2 m. The full response
    # at 1.3 s travels 27.6 m, which fails for the same box if visible.
    assert rv.revised_front_contact(scene, prep, 0., **options) is False
    assert rv.revised_front_contact(scene, prep, 0., extra_front_obstacles=(second,), **options)


def test_warmed_v52_full_two_follower_latency(tmp_path):
    """Time evaluate + feedback for five consecutive active, degraded recovery decisions."""
    import gc
    from collections import deque
    from statistics import median
    from time import perf_counter_ns

    from hegel_contingency._native_kernel import get_native_backend_seal, use_lattice_backend

    config = v5._tree_config(
        tmp_path, dict(v5._FIRM, duration="EARLY"), wait_mode="masked_wait", follower_tail=True,
        **asdict(v5._CONFIG), **v5._V5_FULL, enable_v52_shared_profile=True,
        enable_v52_arrival_window=True, enable_v52_early_handback=True)
    with (patch.dict("os.environ", HC_LATTICE_BACKEND="c99_lattice_v1", HC_REQUIRE_NATIVE_BACKEND="1"),
          use_lattice_backend("c99_lattice_v1")):
        seal = get_native_backend_seal()
        assert seal["backend_id"] == "c99_lattice_v1" and seal["fallback_policy"] == "strict_fail_closed"
        executor = arms.UnifiedContingencyExecutor.from_reset_config(config)
        base, coast = Command(.7, 0., 0.), Command(0., 0., 0.)
        speed, gap, accel, rear = 14.5, 34.2, 0., 19.
        for tick in range(30):
            v5._step(executor, v5._observation(tick=tick, speed_mps=speed), base=coast)
        # Simulate the delayed actuator from the first observation of the van.
        # Two moving followers become visible during the committed protective hold.
        fifo = deque([coast] * round(executor.config.ego_delay_s / DT))
        samples = []
        for tick in range(30, 68):
            applied = fifo.popleft()
            rears = (rear + 6., rear) if tick >= 63 else ()
            obs = v5._approach(tick, gap, 3.85, speed=speed, accel=accel, rears=rears)
            if rears:
                if not samples:
                    assert executor.machine.phase == ManeuverPhase.COMMITTED
                    assert executor.preparation.protective_decel_mps2 is not None
                    assert executor.preparation.execution_envelope.brake_lower_mps2 == pytest.approx(3.65)
                assert len(executor._hidden_sweeps()) == 3
                samples.append((executor.snapshot_state(), obs, applied))
            receipt = v5._step(executor, obs, base=base, applied=applied)
            fifo.append(receipt.u_selected)
            accel = 3. * applied.throttle - 3.65 * applied.brake
            travel = DT * (speed + .5 * DT * accel)
            gap -= travel
            speed += DT * accel
            if rears:
                rear += travel - 13. * DT
                # The hidden STOP margin is already negative. Keep braking
                # through fallback even when no action can clear both ends.
                assert executor.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK
                assert executor._recovery_envelope.available_brake_mps2 == pytest.approx(3.65)
                assert executor.monitor_record["unresolved_conflict"] and receipt.u_selected.brake == 1.
                assert executor.monitor_record["rear_margin_m"] < 0.
                assert executor.monitor_record["front_margin_m"] < 0.

        # Verify actual dispatch once outside the timed block. Every timed tick
        # includes front and rear checks, lane verification, sealing and feedback.
        lib = lattice._native_kernel._library()
        state, obs, applied = samples[0]
        executor.restore_state(state)
        with (patch.object(lib, "hc_lane_segment_ok", wraps=lib.hc_lane_segment_ok) as lane,
              patch.object(lib, "hc_continuous_gap_follower_min_gap",
                           wraps=lib.hc_continuous_gap_follower_min_gap) as follower,
              patch.object(executor, "_preview_early_handback", wraps=executor._preview_early_handback) as preview):
            v5._step(executor, obs, base=base, applied=applied)
            assert lane.called and follower.called and preview.called

        # Collect unrelated fixtures before warm-up. Collection stays enabled
        # through all 100 measurements, including any garbage from these steps.
        gc.collect()
        elapsed = []
        for iteration in range(22):
            for state, obs, applied in samples:
                executor.restore_state(state)
                start = perf_counter_ns()
                executor.evaluate(obs, base)
                executor.advance(applied)
                duration = (perf_counter_ns() - start) / 1.e6
                if iteration >= 2:
                    elapsed.append(duration)
        assert len(elapsed) == 100
        p50, p99, peak = median(elapsed), sorted(elapsed)[98], max(elapsed)
        print(f"V5.2_full strict C99, 100 warm ticks in ms, median {p50:.6f}, p99 {p99:.6f}, max {peak:.6f}")
        assert p50 < 20. and p99 < 35. and peak < 50.


_FULL = dict(v5._V5_FULL, enable_v52_shared_profile=True, enable_v52_arrival_window=True,
             enable_v52_early_handback=True)
_COAST = Command(0., 0., 0.)


@pytest.mark.parametrize("gap,brake,conflict", [(7.72, 1., True), (8.22, .1875, False)])
def test_monitor_rechecks_hidden_stop_before_weakening_full_brake(gap, brake, conflict):
    config = replace(v5._CONFIG, ego_brake_mps2=8.)
    e = arms.UnifiedContingencyExecutor(
        "HEGEL_TREE", config, monitor_version="predictive_v1", lane_verifier_version="actual_v1",
        enable_v52_arrival_window=True, enable_v52_shared_profile=True)
    obs = v5._approach(1, gap, 3.85, 10., 0., rears=(14.,))
    # The final recovery tick still owns the STOP reserve through arbitration.
    e.machine.phase = ManeuverPhase.RECOVERING
    e.machine._remaining = 1
    prep = arms._Preparation(lattice.GRID[0], 0, 10., 0., 0.)
    e._recovery_envelope = e._with_envelope(prep, 3.65, "nominal").execution_envelope
    receipt = v5._step(e, obs, base=Command(0., 0., 1.))
    scene = e._decision_scene(obs, None, owned=False)
    margins = e._executable_front_margins(
        obs, scene, (-8., -1.5, -3., -4.5), *e._v42_delay_bounds(obs),
        horizon=8., include_hidden=True, hidden_only=True, stop_only=True, **e._front_stop_options(3.65))
    if conflict:
        assert margins[:2] == pytest.approx([.05288, -.35268], abs=1.e-5)
        assert max(margins[1:]) < 0.
        # The original full brake has no visible front constraint.
        assert e.monitor_record["front_margin_m"] is None
    else:
        assert e.monitor_record["front_margin_m"] == pytest.approx(margins[1])
    assert receipt.u_selected.brake == brake
    assert e.monitor_record["unresolved_conflict"] is conflict
    assert (e.monitor_record["rear_margin_m"] < 0.) is conflict


def test_unresolved_monitor_maximizes_rear_margin_among_certified_stops():
    config = replace(v5._CONFIG, ego_brake_mps2=8.)
    e = arms.UnifiedContingencyExecutor(
        "HEGEL_TREE", config, monitor_version="predictive_v1", lane_verifier_version="actual_v1",
        enable_v52_arrival_window=True, enable_v52_shared_profile=True)
    e._v5_degraded_monitor_latched = True
    obs = v5._observation(v5._track("occluder", 44., 3.85), v5._track("vehicle", 40., 0.), speed_mps=10.)
    obs = replace(obs, visible_rear_tracks=(v5._track("vehicle", 8.5, 0., 10.),))
    fast, slow = e._v42_delay_bounds(obs)
    targets = (-8., -1.5, -3., -4.5)
    rear = arms._executable_rear_margins(obs, config, targets, slow, (), *e._v42_rear_fifos())
    assert rear[0] == pytest.approx(-12.85)
    assert rear[0] < rear[3] < rear[2] < 0. < rear[1]
    selected = v5._step(e, obs, base=Command(0., 0., 1.)).u_selected
    assert selected.brake == .375 and e.monitor_record["unresolved_conflict"]
    assert e.monitor_record["rear_margin_m"] == pytest.approx(rear[2])
    scene = e._decision_scene(obs, None, owned=False)
    visible = e._executable_front_margins(
        obs, scene, targets, fast, slow, horizon=8., include_hidden=False, **e._front_stop_options(3.65))
    hidden = e._executable_front_margins(
        obs, scene, targets, fast, slow, horizon=8., include_hidden=True, hidden_only=True,
        stop_only=True, **e._front_stop_options(3.65))
    assert visible[1] < 0. and (visible[2], hidden[2]) == pytest.approx((4.56293, 36.02145), abs=1.e-5)

    # Compare held pedals over the same interval for each delayed follower.
    def clearance(brake, gain, delay, ticks):
        follower = v5.matrix._GapFollower(delay, 10.)
        speed, gap = 10., 8.5
        for tick in range(ticks):
            rear_speed = follower.step(speed, gap)
            decel = gain * brake if tick >= round(config.ego_delay_s / DT) else 0.
            end = max(0., speed - decel * DT)
            gap += DT * (.5 * (speed + end) - rear_speed)
            speed = end
        return gap

    assert clearance(1., 3.8, 1.3, 58) == pytest.approx(-.024, abs=.0005)
    assert clearance(selected.brake, 3.8, 1.3, 58) > 6.
    assert clearance(1., 8., 1., 52) < 0.
    assert clearance(selected.brake, 8., 1., 52) == pytest.approx(4.301, abs=.0005)


def _executor(**switches):
    return arms.UnifiedContingencyExecutor(
        "HEGEL_TREE", v5._CONFIG, library_version="v3", monitor_version="predictive_v1",
        lane_verifier_version="actual_v1", **dict(_FULL, **switches))


def _shifted_revision_bank(count):
    """Same three pedestrian hypotheses and degraded gain for both timed searches."""
    e = _executor()
    obs = v5._approach(30, 32.5 - 14.5*DT, 3.85, 14.5, 0.)
    e._update_arrival_locus(obs)
    scene = e._protection_scene(obs, v5._scene(obs))
    escalation = count == 105
    owner = "dv1/y0/early" if escalation else "dv0.5/y0/early"
    q = next(q for q in e.grid if q.contract_id == owner)
    prep = e._with_envelope(arms._Preparation(q, 0, 14.5, 0., 0.), 3.65, "nominal")
    # 54 strengthening requests × 3 delays, or seven authorized FIRM
    # offsets × (3 standard + 12 duration-admissible yield proposals).
    targets = tuple(q for q in e.grid[1:] if not escalation or (q.delta_v == 3. and q.duration_fraction == .6))
    return (scene, prep, .1, targets), dict(
        leaf_path="", prior=.8, conditional_recovery=True, side_clear_fn=lambda _: True,
        allow_yield_bank=escalation, allow_v5_yield_escalation=escalation,
        front_stop_decel=3.65, use_executable_profile=True, **e._arrival_options(3.65))


@pytest.mark.parametrize("count", [162, 105])
def test_shifted_revision_bank_windows_and_warm_latency(count):
    from statistics import median
    from time import perf_counter_ns

    args, options = _shifted_revision_bank(count)
    assert len(options["hidden_sweeps"]) == 3
    with (patch.object(rv, "_crossing", side_effect=AssertionError("unexpected scalar bisection")),
          patch.object(rv, "_crossing_batch", wraps=rv._crossing_batch) as batched):
        decision = rv.evaluate_owned_revision_bank(*args, **options)
    assert len(decision.evaluations) == count
    assert decision.complete and decision.keep_eval.reason == "front"
    assert decision.activate
    assert decision.overlay.target_contract_id == ("dv6.5/y0/yield" if count == 105 else "dv3/y0.4/early")
    assert batched.call_count == (2 if count == 105 else 1)
    # Cache equivalence includes the projected bounds. An equal shift at
    # another terminal speed can have a different heading envelope.
    curves = [pair for call in batched.call_args_list for pair in call.args[0]]
    keys = {(p.T, p.start1, p.duration1, p.lat1, box) for p, box in curves}
    assert len({k[:-1] for k in keys}) < len(keys) == len(curves)
    assert len(curves) < 1 + sum(r.reason != "dynamics" for r in decision.evaluations)

    def scalar(curves, sweeps, y0):
        return [[rv._windows(p, o, box, y0) for o in sweeps] for p, box in curves]

    with patch.object(rv, "_crossing_batch", scalar):
        reference = rv.evaluate_owned_revision_bank(*args, **options)
    assert reference.overlay == decision.overlay
    for actual, expected in zip(decision.evaluations, reference.evaluations, strict=True):
        assert actual.front_margin == pytest.approx(expected.front_margin, abs=1.e-10)
        assert actual.mixed_utility == pytest.approx(expected.mixed_utility, abs=1.e-10)
        assert replace(actual, front_margin=expected.front_margin, mixed_utility=expected.mixed_utility) == expected

    samples = []
    for i in range(13):
        start = perf_counter_ns()
        rv.evaluate_owned_revision_bank(*args, **options)
        if i >= 2:
            samples.append((perf_counter_ns() - start) / 1.e6)
    p50 = median(samples)
    print(f"V5.2 revision bank, {count} proposals, warm median {p50:.6f} ms")
    assert p50 < 35.


def test_slow_monotone_crossing_closes_between_constant_tails():
    p = rv.CombinedProfile(2.5, 12., 0., 0., 0., 1.5, 1., 0., start1=.5, duration1=1.5, lat1=.4)
    o = lattice.CorridorObstacle(20., 21., -.9, -.8, v_y=-.1)
    bounds = (-2.35, 2.35, -1.05, 1.05)
    with patch.object(rv, "_windows", side_effect=AssertionError("monotone crossing")):
        ((intervals,),) = rv._crossing_batch([(p, bounds)], (o,), 0.)
    expected, = rv._windows(p, o, bounds, 0.)
    assert expected == pytest.approx((0., 1.122994))
    assert intervals[0] == pytest.approx(expected, abs=1.e-10)


def test_shifted_crossing_cannot_converge_on_spent_prefix():
    # The relative rate is monotone only on the final 100 ms of the owned
    # shift. An iterate before the measurement can hide an existing overlap.
    p = rv.CombinedProfile(1.1, 12., 0., 0., -1.4, 1.5, 1., .4)
    o = lattice.CorridorObstacle(20., 21., 1.25, 1.26, v_y=.1)
    bounds = (-2.35, 2.35, -1.05, 1.05)
    ((intervals,),) = rv._crossing_batch([(p, bounds)], (o,), 0.)
    expected, = rv._windows(p, o, bounds, 0.)
    assert expected == pytest.approx((0., 2.))
    assert intervals[0] == pytest.approx(expected, abs=1.e-10)


def test_shifted_crossing_batch_keeps_reversals_and_tracking_lag():
    p = rv.CombinedProfile(2.5, 12., 0., .05, -.2, 1.5, 1., .4,
                           start1=.6, duration1=1.8, lat1=-.3)
    box = (-2.35, 2.35, -.1, .1)
    # A slow crosser enters twice as the overlay reverses the shift.
    slow = lattice.CorridorObstacle(20., 21., .21, .22, v_y=.01)
    sweeps = (slow, replace(slow, v_y=-1.5, t_onset=.3), replace(slow, v_y=2., t_clear=.2))
    with patch.object(rv, "_windows", wraps=rv._windows) as general:
        windows, = rv._crossing_batch([(p, box)], sweeps, .08)
    assert general.call_count == 1 and general.call_args.args[1] == slow
    assert len(windows[0]) >= 2
    for o, intervals in zip(sweeps, windows, strict=True):
        expected = rv._windows(p, o, box, .08)
        assert len(intervals) == len(expected)
        for (a, b), (x, y) in zip(intervals, expected, strict=True):
            assert a <= x + 1.e-14 and b >= y - 1.e-14
            assert (a, b) == pytest.approx((x, y), abs=1.e-10)


@pytest.mark.parametrize("delay,accel,start", [(.15, 0., 60), (.15, .25, 58), (.30, 0., 58)])
def test_fresh_approach_keeps_standard_dv2_at_15_mps(tmp_path, delay, accel, start):
    config = v5._tree_config(
        tmp_path, dict(v5._FIRM, duration="EARLY"), wait_mode="masked_wait", follower_tail=True,
        **asdict(replace(v5._CONFIG, ego_delay_s=delay)), **v5._V5_FULL,
        enable_v52_shared_profile=True, enable_v52_arrival_window=True)
    e = arms.UnifiedContingencyExecutor.from_reset_config(config)
    for tick in range(28, 58):
        v5._step(e, v5._observation(tick=tick, speed_mps=15.), base=_COAST)
    for tick in range(58, start + 1):
        obs = v5._approach(tick, 34.3 - .75*(tick-58), 3.85, 15., accel, speed_limit_mps=15.)
        v5._step(e, obs, base=_COAST)
        assert e._wait_decision.contract_id == "dv2/y0/early"
        if tick < start:
            assert e.machine.phase == ManeuverPhase.BASE
    assert e.machine.phase == ManeuverPhase.PREPARING
    assert e.selected_contract_id == "dv2/y0/early" and e.last_applied.gear == 0
    assert e.preparation.execution_envelope.authority_mode == "nominal"
    # A stale capture must age every sweep from the last live frame.
    sweeps = e._hidden_sweeps()
    assert len(sweeps) == 3
    stale = v5._observation(tick=start + 4, speed_mps=15.)
    stale = replace(stale, packets=tuple(replace(p, capture_ns=obs.decision_ns) if p.sensor == "front" else p
                                         for p in stale.packets))
    e._update_arrival_locus(stale)
    for old, new in zip(sweeps, e._hidden_sweeps(), strict=True):
        assert new.s_lo == pytest.approx(old.s_lo - 15.*4*DT)
        assert new.y_lo == pytest.approx(old.y_lo + old.v_y*4*DT)


def test_s1_delayed_stationary_trap_escalates_on_tightening_margin(tmp_path):
    """Spend the full six-tick delay on actuation with a live front range."""
    speed0, gap, y = 14.5, 33.5, 3.85
    # A 0.8 m pedestrian beyond the parked box occupies the lane at tick 64.
    # Coordinates are travel of the ego front from its initial position.
    near = gap + 5.5 + 1.
    far = near + .8 + 4.5
    entry = 64 * DT - (.9 + .4 - 1.2) / 2.8
    exit_s = 64 * DT + (.9 + .4 + 1.2) / 2.8
    assert speed0 * entry > far  # uninterrupted coasting would have cleared first

    def run(policy, first_sighting=-6):
        e = v5._ready_tree(tmp_path, action=dict(v5._FIRM, duration="EARLY"), wait_mode="masked_wait", **policy)
        speed, x, accel = speed0, -6*speed0*DT, 0.
        fifo = [_COAST] * 6
        positions, levels = {}, []
        for k in range(-6, 84):
            positions[k] = x
            front = []
            if k >= first_sighting and gap - x >= -4.5:
                front.append(v5._track("occluder", max(0., gap - x), y))
            if k >= 60 and x <= far:
                front.append(v5._track("pedestrian", max(0., near - x), 1.2 - 2.8 * DT * (k-64), 2.8))
            obs = v5._observation(*front, tick=k+36, speed_mps=speed, accel_mps2=accel)
            previous = e.preparation
            receipt = e.evaluate(obs, _COAST)
            if e.preparation:
                q = e.preparation
                levels.append(q.contract.delta_v + (q.revision.delta_v if q.revision else 0.))
            if k == 0:
                assert e.selected_contract_id == "dv2/y0/early"
            if k == 1 and policy is _FULL:
                assert e.selected_contract_id == "dv2/y0/early" and not e.revision_applied
                assert e._revision_decision.keep_eval.front_margin > 0.
                assert e.preparation.execution_envelope.authority_mode == "nominal"
            if policy is _FULL and e.revision_applied:
                decision = e._revision_decision
                assert decision.keep_eval.reason == "front" and decision.keep_eval.front_margin < 0.
                assert decision.activate and decision.best_eval.front_margin > 0.
                assert 5.5 <= decision.best_eval.target.delta_v <= 8.
                assert e.revision_applied and e.tree.ownership.revision_count == 1
                envelope = e.preparation.execution_envelope
                assert envelope.owner_epoch == previous.execution_envelope.owner_epoch
                assert envelope.authority_mode == "degraded_escalated"
                assert envelope.available_brake_mps2 == 3.65
            fifo.append(receipt.u_selected)
            applied = fifo.pop(0)
            e.advance(applied)
            accel = 3. * applied.throttle - 3.65 * applied.brake
            # Integrate the conservative plant independently. Only a full
            # emergency pedal can use the low-speed segment in this replay.
            high = min(DT, max(0., speed - 6.) / 3.65) if applied.brake == 1. else DT
            x += high * (speed + .5 * high * accel)
            speed += high * accel
            if high < DT:
                accel = -6.
                x += (DT - high) * (speed + .5 * (DT - high) * accel)
                speed += (DT - high) * accel
            assert speed > 0.
        return positions, max(levels)

    for policy in (v5._V42, v5._V5_FULL):
        positions, peak = run(policy)
        assert peak <= 3. and near < positions[64] < far
    # Compare first sightings at 37.85 m and 33.5 m.
    for first in (-6, 0):
        positions, peak = run(_FULL, first)
        assert peak >= 5.5 and exit_s < 83 * DT
        # Positive speed makes this a continuous yield certificate through exit.
        assert positions[83] < near


def test_zero_gap_first_recovery_stop_deficit_keeps_bounded_braking():
    e = _executor(enable_v52_shared_profile=False, enable_v52_arrival_window=False)
    e.machine.phase = ManeuverPhase.COMMITTED
    e.preparation = replace(v5._extended_bounded_decel().preparation, v0=13., speed_floor_mps=5.)
    for tick in range(107, 116):
        t = (115 - tick) * DT
        obs = v5._approach(tick, 6.972*t + .5*3.8*t**2, 3.85, speed=6.972+3.8*t, accel=-3.8)
        if tick == 115:
            assert obs.visible_front_tracks[0]["gap_m"] == 0.
            scene = v5._scene(obs)
            before = e.snapshot_state()
            commands = e._recovery_commands(obs, v5._BASE, e.preparation, "ACTIVE", True)
            assert len(commands) == 3 and commands[0].brake == .625
            hold, first = e._executable_front_margins(
                obs, scene, (-6., -6.*commands[0].brake), *e._v42_delay_bounds(obs),
                horizon=8., include_hidden=True, hidden_only=True, stop_only=True, front_stop_decel=3.8,
                stop_before_only=True)
            assert hold == pytest.approx(.004, abs=.001)
            assert first == pytest.approx(-.104, abs=.001)
            assert e._preview_early_handback(obs, v5._BASE, scene, e.preparation) is False
            assert e.snapshot_state() == before
        receipt = v5._step(e, obs)
        assert e.machine.phase == ManeuverPhase.COMMITTED
        assert e.protective_handoff_mode == "BOUNDED_DECEL" and receipt.u_selected.brake == 1.


def _benign_owner(early=True, bounded=False):
    e = _executor(enable_v52_early_handback=early)
    q = next(q for q in lattice.GRID_V3 if q.contract_id == "dv3/y0/full")
    e.machine.phase = ManeuverPhase.COMMITTED
    prep = arms._Preparation(q, 0, 6., 0., 0., handback_s=2.5)
    if bounded:
        prep = replace(prep, protective_decel_mps2=-3., lateral_dropped=True, speed_floor_mps=3.)
    e.preparation = e._with_envelope(prep, 3.65, "nominal")
    e.advance(Command(0., .04, .5))
    return e


@pytest.mark.parametrize("bounded", [False, True], ids=["r04-E", "r28-N"])
def test_stopped_recovery_finishes_despite_an_uncleared_shadow(bounded):
    e = _benign_owner(bounded=True)
    if bounded:
        # A fresh empty scan alongside the van permits immediate recovery.
        e._update_arrival_locus(v5._approach(48, 0., 3.5, 0., 0.))
        first = 49
    else:
        e.machine.phase = ManeuverPhase.PHYSICAL_FALLBACK
        e._fallback_hidden_veto = True
        e._v42_last_issued_accel = -e.config.ego_brake_mps2
        e._recovery_envelope = e.preparation.execution_envelope
        e.preparation = None
        first = 127
    for tick, remaining in enumerate((3, 2, 1, 0, 0), first):
        obs = (v5._observation(tick=tick, speed_mps=0.) if bounded else
               v5._approach(tick, 2.81, 3.5, 0., 0.))
        assert e._preview_early_handback(obs, v5._BASE, v5._scene(obs), e.preparation) is bounded
        receipt = v5._step(e, obs)
        assert bool(e._hidden_sweeps()) is not bounded
        assert e.machine._remaining == remaining
        assert e.machine.phase == (ManeuverPhase.RECOVERING if remaining else ManeuverPhase.BASE)
        if not remaining:
            assert receipt.u_selected == v5._BASE and e._recovery_envelope is None


@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("gap,deficit", [(.2, True), (3.5, False), (5., False)])
def test_unowned_emergency_keeps_braking_only_until_ramp_stop_is_safe(gap, deficit, early):
    e = _benign_owner(early=early)
    e.machine.phase = ManeuverPhase.PHYSICAL_FALLBACK
    e._fallback_hidden_veto = True
    e._v42_last_issued_accel = -e.config.ego_brake_mps2
    e._recovery_envelope = replace(e.preparation.execution_envelope, authority_mode="degraded_escalated")
    e.preparation = None
    for _ in range(6):
        e.advance(Command(0., 0., 1.))
    obs = v5._approach(12, gap, 3.2, 8., -3.65)
    assert not e._preview_early_handback(obs, _COAST, v5._scene(obs), None)
    receipt = v5._step(e, obs, base=_COAST)
    assert e._fallback_hidden_veto is deficit
    assert e.machine.phase == (ManeuverPhase.PHYSICAL_FALLBACK if deficit else ManeuverPhase.RECOVERING)
    assert receipt.u_selected.brake == (1. if deficit else .75)


@pytest.mark.parametrize("early", [False, True])
@pytest.mark.parametrize("fallback", [False, True])
def test_r20_crossing_protects_the_owned_and_recovery_paths(early, fallback):
    e = _executor(enable_v52_early_handback=early)
    q = lattice.PreventiveContract("dv6.5/y0/yield", 6.5, 0., 1.)
    prep = arms._Preparation(q, 58*arms._TICK_NS, 16.14, .1, 0., override_s=1.8, handback_s=4.)
    e.preparation = e._with_envelope(prep, 3.65, "extended_fallback")
    e.machine.phase = ManeuverPhase.COMMITTED
    # A coasting queue makes the first owned pedal jerk-limited. The
    # independent recovery replay starts just after a hidden front veto.
    for _ in range(6):
        e.advance(_COAST)
    e._v42_last_issued_accel = 0.
    if fallback:
        e.machine.phase = ManeuverPhase.PHYSICAL_FALLBACK
        e._recovery_envelope = e.preparation.execution_envelope
        e.preparation = None
        e._fallback_hidden_veto = e._v5_degraded_monitor_latched = True
        e._v42_last_issued_accel = -6.
    for tick in range(91, 108):
        # Interpolate the two reported observations before emergence.
        gap, speed = 12.1 - .6*(tick-91), 11.54 - .2*(tick-91)
        obs = v5._approach(tick, gap, 3.85, speed, -3.65)
        if tick == 107:
            ped = v5._track("pedestrian", gap + 6.5, .8, 2.8)
            obs = replace(obs, visible_front_tracks=(*obs.visible_front_tracks, ped))
        receipt = v5._step(e, obs, base=Command(.7, 0., 0.))
        if tick == 91:
            assert not e._physical_checks["front_ok"] and receipt.u_selected.brake == 1.
            if fallback:
                assert e.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK
            else:
                assert e.machine.phase == ManeuverPhase.COMMITTED
                assert e.protective_handoff_mode == "BOUNDED_DECEL"
        if tick == 96:
            assert gap == pytest.approx(9.1) and speed == pytest.approx(10.54)
            assert e.machine.phase != ManeuverPhase.BASE and not receipt.u_selected.throttle
        if tick == 107:
            assert receipt.u_selected.brake > 0. and not receipt.u_selected.throttle


@pytest.mark.parametrize("early", [False, True])
def test_hidden_veto_exits_physical_fallback_at_seven(early):
    e = _benign_owner(early=early)
    e.machine.phase = ManeuverPhase.PHYSICAL_FALLBACK
    e._recovery_envelope = e.preparation.execution_envelope
    e.preparation = None
    e._fallback_hidden_veto = True
    e._v42_last_issued_accel = -6.
    for _ in range(6):
        e.advance(_COAST)
    obs = v5._approach(50, .1, 3.85, 7., 0.)
    assert not e._executable_stop_clear(obs, v5._scene(obs), _COAST, **e._front_stop_options(3.65))
    v5._step(e, obs, base=_COAST)
    assert e.machine.phase == ManeuverPhase.RECOVERING and not e._fallback_hidden_veto


def test_arrival_window_does_not_restart_a_finished_shifted_brake():
    e = _executor(enable_v52_early_handback=False)
    q = next(q for q in e.grid if q.contract_id == "dv2/y0/early")
    overlay = rv.RevisionOverlay(86*arms._TICK_NS, 1.5, 1., .15, "dv3/y0.15/full", "",
                                 handback_s=3., override_s=1.6)
    prep = arms._Preparation(q, 70*arms._TICK_NS, 13.82, 0., 0., override_s=1.6,
                             revision=overlay, handback_s=3.)
    e.machine.phase = ManeuverPhase.COMMITTED
    e.preparation = e._with_envelope(prep, None, "nominal")
    applied = Command(.64, 0., 0., gear=1)
    for _ in range(6):
        e.advance(applied)
    for tick in range(119, 124):
        obs = v5._approach(tick, 3.69 - .45*(tick-119), 3.5, 8.8, 1.94)
        if tick == 119:
            command = e._owned_command(obs, v5._scene(obs), e.preparation, v5._BASE)
            assert command.throttle == pytest.approx(.64, abs=.001) and not command.brake
        receipt = v5._step(e, obs, applied=applied)
        if tick == 119:
            assert not e._physical_checks["front_ok"] and receipt.u_selected == v5._BASE
        assert e.protective_handoff_mode != "BOUNDED_DECEL"
        assert receipt.u_selected.throttle > 0. and not receipt.u_selected.brake
    assert e.machine.phase == ManeuverPhase.BASE


@pytest.mark.parametrize("gap,speed,can_stop", [(3.93, 9.51, False), (7., 9.51, True), (16., 11., True)])
@pytest.mark.parametrize("early", [False, True])
def test_expired_floor_hold_requires_a_recoverable_stop(gap, speed, can_stop, early):
    e = _executor(enable_v52_early_handback=early)
    q = lattice.PreventiveContract("dv6.5/y0/yield", 6.5, 0., 1.)
    prep = arms._Preparation(q, 55*arms._TICK_NS, 16.14, 0., 0., speed_floor_mps=9.64,
                             protective_decel_mps2=-5., lateral_dropped=True)
    e.machine.phase = ManeuverPhase.COMMITTED
    e.preparation = e._with_envelope(prep, 3.65, "extended_fallback")
    for _ in range(6):
        e.advance(_COAST)
    obs = v5._approach(105, gap, 3.85, speed, 0.)
    scene = v5._scene(obs)
    before = e.snapshot_state()
    e._update_arrival_locus(obs)
    options = e._front_stop_options(3.65)
    emergency = Command(0., 0., 1.)
    above_floor = speed > prep.speed_floor_mps
    assert e._executable_stop_clear(obs, scene, _COAST, **options) is above_floor
    assert e._executable_stop_clear(obs, scene, emergency, **options) is can_stop
    e.restore_state(before)
    receipt = v5._step(e, obs)
    if can_stop:
        assert e.machine.phase == ManeuverPhase.COMMITTED and receipt.u_selected == emergency
        assert e.protective_handoff_mode == "BOUNDED_DECEL"
        return
    assert e.machine.phase == ManeuverPhase.RECOVERING and receipt.u_selected.throttle > 0.
    # Positive acceleration bounce must not re-arm the full pedal on the
    # following ramp or on the final BASE handoff alongside the parked box.
    for tick in range(106, 118):
        obs = v5._approach(tick, max(0., gap - .48*(tick-105)), 3.85, 9.51, .71 if tick % 2 else 0.)
        assert v5._step(e, obs).u_selected.brake == 0.
    assert e.machine.phase == ManeuverPhase.BASE


def test_expired_bounded_hold_still_checks_for_a_visible_blocker():
    e = _benign_owner(bounded=True)
    e._update_arrival_locus(v5._approach(49, 0., 3.5, 6., 0.))
    obs = v5._observation(v5._track("pedestrian", 1., 0.), tick=50, speed_mps=6.)
    receipt = v5._step(e, obs)
    assert e.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK and not e._physical_checks["front_ok"]
    assert receipt.u_selected.brake == 1.


def _accelerating_owner(early=True, arrival=True):
    e = _executor(enable_v52_early_handback=early, enable_v52_arrival_window=arrival)
    q = next(q for q in e.grid if q.contract_id == "dv2/y0/early")
    e.machine.phase = ManeuverPhase.COMMITTED
    prep = arms._Preparation(q, 64*arms._TICK_NS, 12., 0., 0., override_s=1.6)
    e.preparation = e._with_envelope(prep, None, "nominal")
    for _ in range(6):
        e.advance(Command(.3, 0., 0., gear=1))
    return e


def test_occluded_recourse_cuts_burden_before_van_disappears():
    from hegel_contingency.tree_telemetry import compute_legacy_profile_burden

    def run(early):
        e = _accelerating_owner(early)
        speed, gap, accel = 9., 32., .9
        fifo = [e.last_applied] * 6
        motion = []
        for tick in range(94, 181):
            base = Command(min(1., max(0., (13.-speed)/3.)), 0., 0., gear=1)
            tracks = (v5._track("occluder", max(gap, 0.), 3.5),) if gap >= -4.5 else ()
            obs = v5._observation(*tracks, tick=tick, speed_mps=speed, accel_mps2=accel)
            if tick == 94:
                before = e.snapshot_state()
                assert e._preview_early_handback(obs, base, v5._scene(obs), e.preparation) is early
                assert e.snapshot_state() == before
            receipt = e.evaluate(obs, base)
            if tick < 114:
                assert gap > 0. and e._hidden_sweeps()
                if early:
                    assert e.machine.phase == (ManeuverPhase.RECOVERING if tick < 97 else ManeuverPhase.BASE)
                    assert receipt.u_selected.throttle > .3 and not receipt.u_selected.brake
                else:
                    assert e.machine.phase == ManeuverPhase.COMMITTED
            fifo.append(receipt.u_selected)
            command = fifo.pop(0)
            e.advance(command)
            accel = 3.*command.throttle - 6.*command.brake
            gap -= DT*(speed + .5*DT*accel)
            speed += DT*accel
            motion.append((accel, speed))
        return compute_legacy_profile_burden([(0., 13.)]*87, motion)

    ab, full = run(False), run(True)
    assert 0. < full < ab
    print(f"Occluded 87-tick c_n, AB {ab:.9f}, full {full:.9f}")


@pytest.mark.parametrize("arrival", [False, True])
def test_occluded_recourse_needs_more_than_an_immediate_stop(arrival):
    e = _accelerating_owner(arrival=arrival)
    obs = v5._approach(94, 16., 3.5, 9., .9)
    scene = v5._scene(obs)
    if arrival:
        e._update_arrival_locus(obs)
    ramp = e._recovery_commands(obs, v5._BASE, e.preparation, "ACTIVE", True)
    assert e._executable_stop_clear(obs, scene, ramp[0])
    with patch.object(arms, "_release_stop", wraps=arms._release_stop) as stops:
        assert not e._preview_early_handback(obs, v5._BASE, scene, e.preparation)
    # The latest usable observation and delay must leave a complete stop,
    # even when all short prefixes clear the near face.
    motion, switch, *_ = stops.call_args.args
    assert switch > scene.ego.rho + len(ramp)*DT
    x, speed = motion.sample(switch)
    assert x + speed**2 / 12. > scene.obstacle.s_lo - 2.35


def test_occluded_recourse_needs_a_stationary_locus_and_no_recent_dropped_actor():
    e = _accelerating_owner()
    moving = v5._observation(v5._track("occluder", 32., 3.5, 1.), tick=94, speed_mps=9.)
    assert not e._preview_early_handback(moving, v5._BASE, v5._scene(moving), e.preparation)
    seen = v5._observation(v5._track("pedestrian", 5., 0.), tick=93, speed_mps=9.)
    e._update_track_memory(seen, DT)
    e.previous = seen
    obs = v5._approach(94, 32., 3.5, 9., .9, rears=(50.,))
    assert e._update_track_memory(obs, DT)
    with patch.object(arms, "_monitor_rear_margins", wraps=arms._monitor_rear_margins) as check:
        assert not e._preview_early_handback(obs, v5._BASE, v5._scene(obs), e.preparation)
    assert not check.called


def test_occluded_recourse_requires_rear_settlement_after_reveal():
    e = _accelerating_owner()
    obs = v5._approach(94, 32., 3.5, 9., .9, rears=(50.,))
    with patch.object(arms, "_monitor_rear_margins", wraps=arms._monitor_rear_margins) as check:
        assert not e._preview_early_handback(obs, v5._BASE, v5._scene(obs), e.preparation)
    profiles = check.call_args.args[2]
    margins = arms._monitor_rear_margins(*check.call_args.args)
    moving = [m for m, p in zip(margins, profiles) if p.v[-1] > 0.]
    stopped = [m for m, p in zip(margins, profiles) if p.v[-1] == 0.]
    assert min(moving) > 0. > min(stopped)


def test_occluded_recourse_cannot_cancel_braking_or_ignore_a_new_actor():
    e = _accelerating_owner()
    obs = v5._approach(94, 32., 3.5, 9., .9)
    scene = v5._scene(obs)
    braking = replace(e.preparation, v0=10.)
    assert e._owned_command(obs, scene, braking, v5._BASE).brake > 0.
    assert not e._preview_early_handback(obs, v5._BASE, scene, braking)
    assert not e._preview_early_handback(obs, v5._BASE, scene, replace(
        e.preparation, speed_floor_mps=9., protective_decel_mps2=-5.))
    threat = v5._track("pedestrian", 2., 0.)
    visible = replace(obs, visible_front_tracks=(*obs.visible_front_tracks, threat))
    assert not e._preview_early_handback(visible, v5._BASE, v5._scene(visible), e.preparation)
    assert v5._step(e, obs).arbitration_reason == "recovery_handoff"
    visible = v5._observation(*visible.visible_front_tracks, tick=95, speed_mps=9.)
    assert v5._step(e, visible).u_selected.brake == 1.
    assert e.emergency_active and e.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK


def test_base_throttle_preview_reaches_cruise_and_releases_on_clear_replays():
    e = _benign_owner()
    e.preparation = replace(e.preparation, v0=13.)
    for _ in range(6):
        e.advance(_COAST)
    base = Command(1., 0., 0.)
    obs = v5._approach(1, 68., 3.5, 13., 0., speed_limit_mps=15.)
    # The parked box is outside the routing range but inside the arrival
    # memory. An indefinite throttle hold intersects the slow pedestrian.
    assert v5._scene(obs) is None
    fast = replace(obs, ego=dict(obs.ego, speed_limit_mps=40.))
    assert not e._preview_early_handback(fast, base, None, e.preparation)
    with patch.object(arms, "_monitor_front_margins", wraps=arms._monitor_front_margins) as check:
        assert e._preview_early_handback(obs, base, None, e.preparation)
    profiles = check.call_args.args[3]
    assert len(check.call_args.kwargs["hidden_sweeps"]) == 3
    # Three ramp commands and BASE, their pulses, and all five prefix STOPs.
    assert len(profiles) == 13
    for profile in profiles:
        for motion in (profile.slow, profile.fast):
            assert max(motion.v) <= 15. + 1.e-12
    cruise = profiles[6].fast
    x, v = cruise.sample(8.)
    assert v == pytest.approx(15.)
    assert x - cruise.travel_at(7.) == pytest.approx(15.)
    assert all(profile.fast.v[-1] == 0. for profile in profiles[-5:])
    for tick in range(1, 5):
        obs = v5._approach(tick, 68.-13.*DT*(tick-1), 3.5, 13., 0., speed_limit_mps=15.)
        receipt = v5._step(e, obs, base=base, applied=_COAST)
        assert e.machine.phase == (ManeuverPhase.RECOVERING if tick < 4 else ManeuverPhase.BASE)
        assert not e.emergency_active
    assert receipt.u_selected == base and e._recovery_envelope is None


@pytest.mark.parametrize("guard_exit", [False, True])
def test_rejected_preview_does_not_extend_timed_owner_or_mask_guard_exit(guard_exit):
    e = _benign_owner()
    e.preparation = replace(e.preparation, v0=13.)
    for _ in range(6):
        e.advance(_COAST)
    first = 10 if guard_exit else 49
    for tick in range(first, first + 5):
        if guard_exit and tick > first:
            obs = v5._observation(tick=tick, speed_mps=13., speed_limit_mps=15.)
        else:
            obs = v5._approach(tick, 38.-13.*DT*(tick-first), 3.5, 13., 0., speed_limit_mps=15.)
        # Guard exit has fresh empty scans. A live occluder vetoes early
        # handback even if the next command has an executable stop.
        assert e._preview_early_handback(obs, v5._BASE, v5._scene(obs), e.preparation) is (
            guard_exit and tick > first)
        receipt = v5._step(e, obs)
        if tick == first:
            assert e.machine.phase == ManeuverPhase.COMMITTED
            assert e.preparation.handback_s == 50 * DT
        elif tick < first + 4:
            assert receipt.guard_state == ("OUT" if guard_exit else "ACTIVE")
            assert e.preparation is None and e._recovery_envelope is not None
            assert e.machine.phase == ManeuverPhase.RECOVERING
            if guard_exit:
                assert receipt.u_selected == receipt.u_proposed and not e.emergency_active
            else:
                assert receipt.u_selected.brake > 0.
        else:
            assert e.machine.phase == ManeuverPhase.BASE and e._recovery_envelope is None
            assert receipt.u_selected == v5._BASE


@pytest.mark.parametrize("tick,start,v0,a0,speed,gap,y", [
    (60, 59, 16.16, .10, 16.16, 35.38, 3.5),  # 21/E first owned tick
    (101, 71, 15., .61, 13., 12., 3.2),       # 44/E end of early preparation
])
def test_active_crossing_vetoes_throttle_handback(tick, start, v0, a0, speed, gap, y):
    e = _executor()
    early = tick - start > 1
    q = (next(q for q in lattice.GRID_V3 if q.contract_id == "dv2/y0/early") if early else
         lattice.PreventiveContract("dv5.5/y0/yield", 5.5, 0., 1.))
    e.machine.phase = ManeuverPhase.COMMITTED if early else ManeuverPhase.PREPARING
    prep = arms._Preparation(q, start * arms._TICK_NS, v0, a0, 0., override_s=1.8)
    if early:
        e._measured_brake_decel, e._measured_brake_gear = 3.65, 0
    e.preparation = e._with_envelope(prep, 3.65, "nominal" if early else "extended_fallback")
    obs = v5._approach(tick, gap, y, speed, 0. if early else a0, speed_limit_mps=15.)
    assert not e._preview_early_handback(obs, v5._BASE, v5._scene(obs), e.preparation)
    receipt = v5._step(e, obs)
    assert e.machine.phase not in (ManeuverPhase.BASE, ManeuverPhase.RECOVERING)
    assert receipt.u_selected.brake > 0.


@pytest.mark.parametrize("geometry", [{}, {"geometry_valid": False}, {"lateral_offset_m": 1.3}])
def test_early_handback_needs_actual_lane_certificate_even_with_upgraded_scene(geometry):
    e = _benign_owner()
    obs = v5._observation(tick=1, speed_mps=6., **geometry)
    e.lane_verifier_version = "legacy"
    assert not e._preview_early_handback(obs, _COAST, None, e.preparation)
    upgraded = replace(v5._scene(v5._approach(1, 33., 3.2, 6., 0.)), occluder=None)
    assert not e._preview_early_handback(obs, _COAST, upgraded, e.preparation)
    e.lane_verifier_version = "actual_v1"
    legacy = replace(upgraded, ego=replace(upgraded.ego, lane_verifier_version="legacy"))
    assert not e._preview_early_handback(obs, _COAST, legacy, e.preparation)
    assert e._preview_early_handback(obs, _COAST, None, e.preparation) is (not geometry)


@pytest.mark.parametrize("constraint", [{"geometry_valid": False}, {"lateral_offset_m": 1.3}, {"blocked": True}])
def test_empty_guard_exit_cannot_bypass_rejected_handback(constraint):
    e = _benign_owner()
    if "blocked" not in constraint:
        e.advance(Command(0., 0., .5))
    e._update_arrival_locus(v5._approach(0, 5., 3.5, 6., 0.))
    obs = v5._observation(tick=1, speed_mps=6., **constraint)
    assert not e._preview_early_handback(obs, _COAST, None, e.preparation)
    receipt = v5._step(e, obs, base=_COAST)
    assert receipt.guard_state == "OUT"
    assert e.machine.phase not in (ManeuverPhase.RECOVERING, ManeuverPhase.BASE)


@pytest.mark.parametrize("first,gap,y,speed,v0", [
    pytest.param(85, 16., 3.85, 12.6, 16.14, id="r20-N"),
    pytest.param(78, 20.29, 3.2, 13.643, 14.608, id="r28-N"),
])
@pytest.mark.parametrize("clear_early", [False, True])
def test_benign_bounded_handback_never_increases_burden(first, gap, y, speed, v0, clear_early):
    from hegel_contingency.tree_telemetry import compute_legacy_profile_burden

    def run(early, legacy=False):
        e = _executor(enable_v52_early_handback=early, enable_v52_shared_profile=not legacy,
                      enable_v52_arrival_window=not legacy)
        q = lattice.PreventiveContract("dv6.5/y0/yield", 6.5, 0., 1.)
        prep = arms._Preparation(q, 58*arms._TICK_NS, v0, 0., 0., handback_s=2.5,
                                 speed_floor_mps=v0-q.delta_v, protective_decel_mps2=-5., lateral_dropped=True)
        e.machine.phase = ManeuverPhase.COMMITTED
        e.preparation = prep if legacy else e._with_envelope(prep, 3.65, "extended_fallback")
        fifo = [Command(0., 0., 1.)] * round(e.config.ego_delay_s / DT)
        for command in fifo:
            e.advance(command)
        distance, v, accel = gap, speed, 0.
        motion = []
        for tick in range(first, first + 87):
            # A fresh clear lane after five frames tests early handback.
            # Otherwise keep the van until it leaves the front sector.
            visible = tick < first + 5 if clear_early else distance + 2.25 + 2.75 >= y
            tracks = (v5._track("occluder", max(0., distance), y),) if visible else ()
            obs = v5._observation(*tracks, tick=tick, speed_mps=v, accel_mps2=accel)
            fifo.append(e.evaluate(obs, _COAST).u_selected)
            applied = fifo.pop(0)
            e.advance(applied)
            accel = -3.65 * applied.brake
            distance -= DT * (v + .5*DT*accel)
            v += DT * accel
            motion.append((accel, v))
        assert e.machine.phase == ManeuverPhase.BASE
        return compute_legacy_profile_burden([(0., speed)] * 87, motion, v_ref=speed)

    ab, full = run(False), run(True)
    assert 0. < full <= ab
    if clear_early:
        assert full < ab and full <= run(False, legacy=True)


def test_benign_release_cuts_fixed_horizon_burden_without_delaying_braking():
    from hegel_contingency.tree_telemetry import compute_legacy_profile_burden

    def run(early, *, legacy=False):
        e = _executor(enable_v52_early_handback=early, enable_v52_shared_profile=not legacy,
                      enable_v52_arrival_window=not legacy)
        speed, accel = 10., 0.
        # The last censored frame coincides with far-face clearance. Until
        # then all three policies have the same coast FIFO and owner clock.
        q = next(q for q in e.grid if q.contract_id == "dv3/y0/full")
        prep = arms._Preparation(q, 0, speed, 0., 0.)
        e.machine.phase = ManeuverPhase.COMMITTED
        e.preparation = prep if legacy else e._with_envelope(prep, None, "nominal")
        for tick in range(12):
            if not legacy:
                e._update_arrival_locus(v5._approach(
                    tick, max(0., .5 - .5*tick), 3.5, speed, accel, ego_half_length_m=2.75))
            e.advance(_COAST)
        fifo = [_COAST] * 6
        release = None
        motion = []
        for tick in range(12, 107):
            front = (v5._track("occluder", 0., 3.5),) if tick == 12 else ()
            obs = v5._observation(*front, tick=tick, speed_mps=speed, accel_mps2=accel, ego_half_length_m=2.75)
            receipt = e.evaluate(obs, _COAST)
            if tick == 12 and not legacy:
                assert e._arrival_state.loci[0].occlusion_cleared and not e._hidden_sweeps()
            fifo.append(receipt.u_selected)
            applied = fifo.pop(0)
            e.advance(applied)
            if e.machine.phase == ManeuverPhase.RECOVERING and release is None:
                release = tick
            accel = -3.65 * applied.brake
            speed += DT * accel
            motion.append((accel, speed))
        assert all(a == 0. for a, _ in motion[87:]) and all(c.brake == 0. for c in fifo)
        return release, compute_legacy_profile_burden([(0., 10.)] * 87, motion)

    old_tick, old_cost = run(False, legacy=True)
    ab_tick, ab_cost = run(False)
    new_tick, new_cost = run(True)
    assert (old_tick, ab_tick, new_tick) == (13, 13, 12)
    assert new_cost == 0. < min(old_cost, ab_cost)
    print(f"Benign 87-tick c_n, V5 {old_cost:.9f}, AB {ab_cost:.9f}, full {new_cost:.9f}")


@pytest.mark.parametrize("bounded", [False, True])
def test_verified_ramp_revalidates_and_aborts_on_new_threat(bounded):
    e = _benign_owner(bounded=bounded)
    prep = e.preparation
    seen = v5._approach(0, 5., 3.5, 6., 0.)
    e._update_arrival_locus(seen)
    obs = v5._observation(tick=1, speed_mps=6.)
    before = e.snapshot_state()
    assert e._preview_early_handback(obs, _COAST, v5._scene(obs), prep) is True
    assert e.snapshot_state() == before
    first = v5._step(e, obs, base=_COAST)
    assert first.u_selected == Command(0., .03, .375)
    assert e.machine.phase == ManeuverPhase.RECOVERING and e.preparation is None
    assert e._recovery_envelope == prep.execution_envelope
    state = e.snapshot_state()
    restored = _executor()
    restored.restore_state(state)
    assert restored._arrival_state == e._arrival_state
    with pytest.raises(ValueError, match="incompatible"):
        _executor(enable_v52_arrival_window=False).restore_state(state)
    threat = v5._observation(v5._track("pedestrian", 1., 0.), tick=2, speed_mps=6.)
    actual, replay = (v5._step(item, threat, base=_COAST) for item in (e, restored))
    assert actual == replay and actual.u_selected.brake == 1.
    assert e.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK
    assert e.emergency_active and e._recovery_envelope == prep.execution_envelope
    assert e._arrival_state.loci[0].first_seen_ns == seen.decision_ns
    assert restored.snapshot_state() == e.snapshot_state()



@pytest.mark.parametrize("sensor", ["front", "speed", "rear", "lidar"])
def test_preview_fails_closed_on_stale_packet(sensor):
    e = _benign_owner()
    obs = v5._observation(tick=1, speed_mps=6.)
    assert e._preview_early_handback(obs, _COAST, None, e.preparation)
    stale = replace(obs, packets=tuple(p for p in obs.packets if p.sensor != sensor))
    assert not e._preview_early_handback(stale, _COAST, v5._scene(obs), e.preparation)


def test_second_prefix_stop_vetoes_safe_first_and_base():
    # The ramp is a coast. BASE clears this late crossing before entry, and
    # braking after one tick stops at 9.90 m. Two ticks reach 10.35 m.
    e = _executor(enable_v52_arrival_window=False, enable_v52_shared_profile=False,
                  enable_v5_hidden_physics=False)
    e.machine.phase = ManeuverPhase.COMMITTED
    prep = arms._Preparation(lattice.GRID[0], 0, 9., 0., 0.)
    obs = v5._approach(1, 0., 3.5, 9., 0.)
    hidden = lattice.CorridorObstacle(12.45, 13.25, -.4, .4, t_onset=2., t_clear=3.)
    scene = replace(v5._scene(obs), obstacle=hidden)
    assert 9.*2. > hidden.s_hi + 2.35
    assert e._executable_stop_clear(obs, scene, _COAST)
    assert not e._preview_early_handback(obs, _COAST, scene, prep)
    assert e._preview_early_handback(obs, _COAST, replace(
        scene, obstacle=replace(hidden, s_lo=14.1, s_hi=14.9)), prep)


def test_preview_checks_side_lane_and_scopes_ghost_to_absent_follower():
    e = _benign_owner()
    blocked = v5._observation(tick=1, blocked=True, speed_mps=6.)
    assert not e._preview_early_handback(blocked, _COAST, None, e.preparation)
    invalid = v5._observation(tick=1, geometry_valid=False, speed_mps=6.)
    assert not e._preview_early_handback(invalid, _COAST, None, e.preparation)
    close = v5._observation(tick=1, rears=(1.,), speed_mps=6.)
    assert not e._preview_early_handback(close, _COAST, None, e.preparation)
    for _ in range(6):
        e.advance(_COAST)
    obs = v5._observation(tick=1, rears=(30.,), speed_mps=13.)
    assert e._preview_early_handback(obs, _COAST, None, e.preparation)
    prev = v5._observation(v5._track("pedestrian", 2., 0.), tick=0, speed_mps=13.)
    e._update_track_memory(prev, DT)
    e.previous = prev
    assert e._update_track_memory(obs, DT)
    assert e._preview_early_handback(obs, _COAST, None, e.preparation)
    assert not e._preview_early_handback(replace(obs, visible_rear_tracks=()), _COAST, None, e.preparation)


def test_unowned_base_never_injects_ghost_with_visible_follower():
    a, b = _executor(), _executor(enable_v52_early_handback=False)
    for tick in range(5):
        front = (v5._track("pedestrian", 6., 0.),) if tick == 0 else ()
        obs = v5._observation(*front, tick=tick, speed_mps=13., rears=(14.9,))
        with patch.object(a, "_shared_predictive_monitor", wraps=a._shared_predictive_monitor) as monitor:
            actual = v5._step(a, obs, base=_COAST)
        expected = v5._step(b, obs, base=_COAST)
        assert monitor.call_args.args[0].visible_front_tracks == front
        assert actual.u_selected == expected.u_selected
        if tick:
            assert a._track_memory[0]["age_ticks"] == tick
            assert a.machine.phase == ManeuverPhase.BASE and actual.u_selected == _COAST


def test_no_dropout_handback_or_synthetic_tree_features(tmp_path):
    e = v5._ready_tree(tmp_path, **_FULL)
    e.machine.phase = ManeuverPhase.COMMITTED
    e.preparation = _benign_owner(bounded=True).preparation
    e.owner_leaf = e.tree.ownership.update("COMMITTED", "")
    seen = v5._approach(30, 5., 3.5, 6., 0.)
    e._update_arrival_locus(seen)
    with patch.object(e, "_v3_features", wraps=e._v3_features) as route:
        for tick in range(31, 37):
            obs = v5._observation(tick=tick, speed_mps=6.)
            obs = replace(obs, packets=tuple(p for p in obs.packets if p.sensor != "front"))
            assert not e._preview_early_handback(obs, v5._BASE, None, e.preparation)
            receipt = v5._step(e, obs)
            assert e.machine.phase not in (ManeuverPhase.RECOVERING, ManeuverPhase.BASE)
            assert receipt.u_selected.throttle == 0.
            assert e._arrival_state.loci[0].first_seen_ns == seen.decision_ns
        assert not route.called
        actor = v5._track("vehicle", 45., -4., 6.)
        obs = v5._observation(actor, tick=37, speed_mps=6.)
        v5._step(e, obs)
        assert route.call_args.args[0].visible_front_tracks == (actor,)
        assert route.call_args.args[1].occluder is None and not route.call_args.args[1].extra_solids
        assert not e._preview_early_handback(obs, v5._BASE, v5._scene(obs), e.preparation)



def test_recovery_reserves_rotating_corners_and_complete_lateral_exit():
    e = _benign_owner()
    # The front-left corner sweeps into this parked box during the return
    # from +0.5 m even though both axis-aligned endpoint boxes clear.
    parked = v5._observation(v5._track("vehicle", 1., -2.555), tick=1,
                             speed_mps=3.6, lateral_offset_m=.5)
    assert not e._preview_early_handback(parked, _COAST, v5._scene(parked), e.preparation)
    base = Command(1./3., 0., 0.)
    e = _benign_owner()
    for _ in range(6):
        e.advance(base)
    late = v5._observation(v5._track("pedestrian", 33.2, 2.25, .8), tick=1,
                           speed_mps=4., lateral_offset_m=.5)
    assert not e._preview_early_handback(late, base, v5._scene(late), e.preparation)


def test_timed_handback_cannot_use_straight_backup_to_certify_turning_ramp():
    e = _benign_owner()
    e.preparation = replace(e.preparation, v0=13.)
    obs = v5._observation(v5._track("occluder", 38., 3.5), v5._track("pedestrian", 1., 1.55),
                          tick=50, speed_mps=13., speed_limit_mps=15.)
    first = e._recovery_commands(obs, v5._BASE, e.preparation, "ACTIVE", True)[0]
    assert first.steer == .03
    assert e._executable_stop_clear(obs, v5._scene(obs), first, front_stop_decel=3.65)
    assert not e._preview_early_handback(obs, v5._BASE, v5._scene(obs), e.preparation)
    receipt = v5._step(e, obs)
    assert e.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK
    assert receipt.u_selected.steer == 0.


def test_final_recovery_tick_keeps_the_base_monitor_box():
    e = _executor(enable_v52_shared_profile=False, enable_v5_hidden_physics=False)
    e.machine.phase = ManeuverPhase.RECOVERING
    e.machine._remaining = 1
    obs = v5._observation(v5._track("pedestrian", 2., 1.5), tick=1, speed_mps=8.)
    assert not e._preview_early_handback(obs, _COAST, v5._scene(obs), None)
    receipt = v5._step(e, obs, base=_COAST)
    assert e.machine.phase == ManeuverPhase.PHYSICAL_FALLBACK and receipt.u_selected.brake == 1.


def test_shared_ramp_respects_strong_brake_floor_and_base_dominance():
    e = _benign_owner(bounded=True)
    obs = v5._observation(tick=1, speed_mps=3.2)
    ramp = e._recovery_commands(obs, _COAST, e.preparation, "ACTIVE", True)
    v_end = 3.2 - 6.*DT*(e.last_applied.brake + sum(c.brake for c in ramp))
    assert v_end == pytest.approx(3.)
    stop = Command(0., 0., 1.)
    assert all(c.brake == 1. for c in e._recovery_commands(obs, stop, e.preparation, "ACTIVE", True))


def test_unowned_shadow_does_not_brake_but_visible_threat_still_does():
    e = _executor()
    seen = v5._approach(1, 8.5, 3.2, 8., 0.)
    assert v5._step(e, seen, base=_COAST).u_selected == _COAST
    assert v5._step(e, v5._observation(tick=2, speed_mps=8.), base=_COAST).u_selected == _COAST
    absent = v5._observation(tick=3, speed_mps=8.)
    # The old hidden STOP veto on this empty BASE frame bypassed tree authority.
    assert v5._step(e, absent, base=_COAST).u_selected == _COAST
    assert not e.emergency_active and e._arrival_state.loci
    visible = v5._observation(v5._track("pedestrian", 1., 0.), tick=4, speed_mps=8.)
    assert v5._step(e, visible, base=_COAST).u_selected.brake == 1.
    assert e.emergency_active


@pytest.mark.parametrize("rears", [(), (4.5,)])
def test_parked_van_pass_in_unowned_base_matches_visible_monitor(rears):
    e = _executor(enable_v52_early_handback=False)
    reference = arms.UnifiedContingencyExecutor("B0_emg", v5._CONFIG, monitor_version="predictive_v1")
    # The PASS tree sees a van approaching, a censored gap and finally a
    # clear lane. A close follower must never be exposed to a hidden veto.
    for tick in range(88):
        gap = 40.3 - 13.*DT*tick
        tracks = [v5._track("occluder", max(gap, 0.), 3.5)] if gap >= -4.5 else []
        obs = v5._observation(*tracks, tick=tick, rears=rears, speed_mps=13.)
        receipt = v5._step(e, obs, base=_COAST)
        baseline = v5._step(reference, obs, base=_COAST)
        assert e.machine.phase == ManeuverPhase.BASE and e.preparation is e._recovery_envelope is None
        assert not e.emergency_active and receipt.arbitration_reason != "visible_emergency"
        assert receipt.u_selected == baseline.u_selected == _COAST
        if tick < 62:
            assert len(e._hidden_sweeps()) == 3
    assert not e._arrival_state.loci



def test_delayed_revision_cannot_spend_the_last_executable_stop(tmp_path):
    e = v5._ready_tree(tmp_path, action=dict(v5._FIRM, duration="EARLY"), wait_mode="masked_wait", **_FULL)
    base = Command(.7, 0., 0.)
    v5._step(e, v5._approach(30, 30.5, 2.4, speed=14.5, accel=0.), base=base)
    assert e.selected_contract_id == "dv2/y0/early"
    e._measured_brake_decel, e._measured_brake_gear = 3.2, 0
    obs = v5._approach(31, 30.5 - 14.5*DT, 2.4, speed=14.5, accel=0.)
    with patch.object(arms, "evaluate_owned_revision_bank", wraps=rv.evaluate_owned_revision_bank) as bank:
        receipt = v5._step(e, obs, base=base)
    kwargs = dict(bank.call_args.kwargs)
    assert kwargs.pop("max_hidden_wait_s") == 0.
    # Both waiting periods would appear competitive without the queued
    # weak-brake STOP check. No change to the activation threshold is needed.
    unconstrained = rv.evaluate_owned_revision_bank(*bank.call_args.args, **kwargs)
    assert unconstrained.j_wait > 0. and not unconstrained.activate
    assert e._revision_decision.keep_eval.reason == "front" and e._revision_decision.j_wait == 0.
    assert e.revision_applied and e.selected_contract_id == "dv4.5/y0/yield"
    assert e.preparation.execution_envelope.available_brake_mps2 == 3.2
    assert e._executable_stop_clear(obs, v5._scene(obs), receipt.u_selected, **e._front_stop_options(3.2))


@pytest.mark.parametrize("gap,remaining", [(2.1, 1), (3.1, 2), (9.5, 1)])
def test_zero_gap_association_respects_front_sector_before_retirement(gap, remaining):
    e = _benign_owner()
    e._update_arrival_locus(v5._approach(0, gap, 3.5, 10., 0.))
    for tick in range(1, 29):
        e._update_arrival_locus(v5._observation(tick=tick, speed_mps=10.))
    prior, = e._arrival_state.loci
    # On tick 29 the prior's upper near-edge bound is -10.10, -9.10 or
    # -2.70 m. Only the last can overlap the fresh front sector [-2.80, 2.30].
    prior_upper = prior.s_far - 5.5 - 10.*DT
    assert prior_upper == pytest.approx(gap - 12.2)
    fresh = v5._approach(29, 0., 3.5, 10., 0.)
    e._update_arrival_locus(fresh)
    assert len(e._arrival_state.loci) == remaining
    current = e._arrival_state.loci[-1]
    assert current.gap_censored and current.last_seen_ns == fresh.decision_ns
    assert current.s_near == pytest.approx(-2.8)
    if gap == 9.5:
        assert current.first_seen_ns == 0
        assert current.s_far - 5.5 == pytest.approx(prior_upper)
    else:
        assert current.first_seen_ns == fresh.decision_ns
        assert current.s_far - 5.5 == pytest.approx(2.3)
        # The old locus retires before this dropout. The new one must
        # still veto release even with no visible occluder in the scene.
        absent = v5._observation(tick=31, speed_mps=10.)
        absent = replace(absent, packets=tuple(p for p in absent.packets if p.sensor != "front"))
        e._update_arrival_locus(absent)
        retained, = e._arrival_state.loci
        assert retained.first_seen_ns == fresh.decision_ns
        assert not retained.occlusion_cleared and e._hidden_sweeps()
        assert not e._preview_early_handback(absent, _COAST, None, e.preparation)


def test_expired_prior_cannot_consume_zero_gap_after_delayed_braking():
    e = _benign_owner()
    e._update_arrival_locus(v5._approach(0, 1.5, 3.5, 26., 0.))
    # Six ticks of actuator delay, then five intervals of weak braking.
    for tick in range(1, 11):
        e._update_arrival_locus(v5._observation(
            tick=tick, speed_mps=26. - 3.65 * DT * max(0, tick - 6), accel_mps2=-3.65 if tick > 6 else 0.))
    prior, = e._arrival_state.loci
    travel = DT * (26. - 4.5 * DT * 3.65)
    assert prior.s_far - travel + 1.8 == pytest.approx(-3.0859375)  # behind the padded rear at -2.35 m
    fresh = v5._approach(11, 0., 3.5, 26. - 5 * DT * 3.65, -3.65)
    e._update_arrival_locus(fresh)
    current, = e._arrival_state.loci
    assert current.first_seen_ns == fresh.decision_ns and current.gap_censored
    assert (current.s_near, current.s_far) == pytest.approx((-2.8, 7.8))
    absent = v5._observation(tick=12, speed_mps=26. - 6 * DT * 3.65, accel_mps2=-3.65)
    absent = replace(absent, packets=tuple(p for p in absent.packets if p.sensor != "front"))
    e._update_arrival_locus(absent)
    assert e._hidden_sweeps()
    assert not e._preview_early_handback(absent, _COAST, None, e.preparation)


@pytest.mark.parametrize("name", ["enable_v52_shared_profile", "enable_v52_arrival_window",
                                  "enable_v52_early_handback"])
def test_causal_replay_rejects_deleted_v52_switch(tmp_path, name):
    matrix = v5.matrix
    config = v5._tree_config(tmp_path, **asdict(v5._CONFIG), **_FULL)
    worker = matrix._tree_worker()
    run = {}
    matrix._reset_policy(SimpleNamespace(request=worker.handle), run, "contingency", config)
    assert run[name] is True
    manifest = matrix.policy_seal("HEGEL_TREE", config)
    with pytest.raises(ValueError, match=name):
        matrix.policy_seal("HEGEL_TREE", dict(config, **{name: 1}))
    step = make_step(0, v5._observation().ego, [], [], [], [], [])
    offer = worker.handle(step)
    receipt = worker.handle(dict(cmd="feedback", applied=offer["u_selected"]))
    tick = dict(observation=step, receipt=receipt, offered_trace=offer["trace_digest"])
    v5._round_trip_trace_and_seal(config, run, [tick], manifest)
    matrix._verify_ref_seal("HEGEL_TREE", dict(run, config=config), manifest)
    del run[name]
    missing = SimpleNamespace(request=lambda _: dict(run, schema=matrix.SCHEMA_VERSION))
    with pytest.raises(ValueError, match="reset"):
        matrix._reset_policy(missing, {}, "contingency", config)
    # Changing just one switch must invalidate even a cached reference seal.
    with pytest.raises(ValueError, match="manifest"):
        matrix._verify_ref_seal("HEGEL_TREE", dict(run, config=config), manifest)
    del receipt[name]
    with pytest.raises(ValueError, match="decision_state_digest"):
        matrix._trace([tick], "HEGEL_TREE", settings_digest=run["settings_digest"], causal_config=config)


@pytest.mark.parametrize("heading,expected", [(0., .0073), (.08, -.0647)])
def test_arrival_heading_reverses_marginal_stop_in_every_verifier(heading, expected):
    """P0-6. The front corner moves .08 × .9 m beyond the aligned half-length."""
    ego = lattice.KinematicEnvelope(v0=10., lane_verifier_version="actual_v1", psi0=heading)
    near = 10.*.3 + 100./12. + 2.35 + .0073
    crossing = lattice.CorridorObstacle(near, near + 1., -.4, 2.9, v_y=-1.5)
    scene = lattice.SceneGeometry(ego, crossing, occluder=lattice.OccluderBox(1., 3., 3., 5.))
    options = dict(hidden_sweeps=(crossing,), allow_hidden_rolling=False)
    prep = arms._Preparation(lattice.GRID[0], 0, 10., 0., 0.)
    _, _, (margin, _, _) = rv._owned_motion(scene, prep, 0., False, (), **options)
    assert margin == pytest.approx(expected)
    assert rv.revised_front_contact(scene, prep, 0., **options) is (expected < 0.)
    for verify in (lattice.evaluate_backward_library, lattice.evaluate_forward_library):
        row, = verify(scene, lattice.GRID[:1], (0.,), **options)
        assert row.front_margin == pytest.approx(margin, abs=1.e-10)
        assert row.reason == ("front" if expected < 0. else "verified")


@pytest.mark.parametrize("vy", [0., -.1, -1.5])
def test_projected_shift_and_interrupted_stop_match_owned_windows(vy):
    """Exercise canceled shifts, the general solver and monotone crossings."""
    ego = lattice.KinematicEnvelope(v0=9., lane_verifier_version="actual_v1", y_min=-2.4, y_max=2.4,
                                    psi0=.03, box_yaw_rad=.08, box_offset_x=.2, box_offset_y=-.2)
    scene = lattice.SceneGeometry(ego, lattice.CorridorObstacle(50., 51., -.4, .4))
    crossing = lattice.CorridorObstacle(11.86, 12.86, 1.75, 2., v_y=vy)
    options = dict(hidden_sweeps=(crossing,), allow_hidden_rolling=False)
    q = next(c for c in lattice.GRID_V3 if c.contract_id == "dv2/y0.25/full")
    grid = lattice.GRID[0], q
    prep = arms._Preparation(q, 0, 9., 0., 0.)
    p = lattice._profiles(grid, (0.,), scene.T, 0., None)
    nominal = lattice._front_windows(scene, p, hidden_sweeps=(crossing,))
    owned = rv.combined_profile(scene, prep, 0.)
    bounds = rv.front_box_bounds(ego, owned)
    windows = rv._windows(owned, crossing, bounds, prep.y0)
    if vy:
        assert nominal.rows[-1] == 1
        assert (nominal.first[-1], nominal.last[-1]) == pytest.approx(windows[0], abs=1.e-10)
    else:
        # Only STOP cancellation reserves the full lane for this parked box.
        assert not windows and nominal.n_hazard == nominal.n_visible
    _, _, (margin, _, _) = rv._owned_motion(scene, prep, 0., False, (), **options)
    assert margin == pytest.approx(-.0207523484)
    for verify in (lattice.evaluate_backward_library, lattice.evaluate_forward_library):
        row = verify(scene, grid, (0.,), **options)[1]
        assert row.reason == "front" and row.front_margin == pytest.approx(margin, abs=1.e-10)


@pytest.mark.parametrize("kind", ["visible", "solid", "hidden"])
def test_arrival_uses_same_offset_box_for_every_stationary_track(kind):
    # The unrotated footprint misses this box laterally and stops .06 m short.
    ego = lattice.KinematicEnvelope(v0=9., lane_verifier_version="actual_v1", y_min=-2.4, y_max=2.4,
                                    psi0=.03, box_yaw_rad=.08, box_offset_x=.2, box_offset_y=-.2)
    close = lattice.CorridorObstacle(11.86, 12.86, -1.45, -1.35)
    far = lattice.CorridorObstacle(50., 51., -.4, .4)
    scene = lattice.SceneGeometry(ego, close if kind == "visible" else far,
                                  extra_solids=(close,) if kind == "solid" else ())
    hidden = close if kind == "hidden" else replace(far, v_y=-1.5)
    options = dict(hidden_sweeps=(hidden,), allow_hidden_rolling=False)
    prep = arms._Preparation(lattice.GRID[0], 0, 9., 0., 0.)
    _, _, (margin, _, _) = rv._owned_motion(scene, prep, 0., False, (), **options)
    assert margin == pytest.approx(-.0370349517)
    for verify in (lattice.evaluate_backward_library, lattice.evaluate_forward_library):
        row, = verify(scene, lattice.GRID[:1], (0.,), **options)
        assert row.reason == "front" and row.front_margin == pytest.approx(margin, abs=1.e-10)
