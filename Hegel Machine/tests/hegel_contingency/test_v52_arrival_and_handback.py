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


def _advance_locus(state, tick, *tracks, speed=10., accel=0., **geometry):
    obs = v5._observation(*tracks, tick=tick, speed_mps=speed, accel_mps2=accel, **geometry)
    return state.advance(obs, arms._ego_envelope(obs.ego, v5._CONFIG, "actual_v1"))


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
    # The parked box has passed before the broadside car's last possible
    # footprint. Heading and box rotation extend the padded rear overhang.
    for tick in range(12, 40):
        state = _advance_locus(state, tick, **geometry)
        if not state.loci:
            break
        assert state.loci[0].last_seen_ns == 550_000_000
    # Initial farthest face at 15.2 m, padded rear at -2.35 or -3.205 m.
    assert tick == (37 if yaw else 36)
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
def test_global_observation_age_uses_past_travel_once(speed, accel):
    from hegel_contingency.locus_arrival import ArrivalState, OBSERVATION_AGE_S

    assert OBSERVATION_AGE_S == (0., .30)
    state = ArrivalState()
    for tick in range(6):
        state = _advance_locus(state, tick, speed=speed - (6 - tick)*DT*accel, accel=accel)
    obs = v5._observation(v5._track("occluder", 25., 3.5), tick=6, speed_mps=speed, accel_mps2=accel)
    ego = arms._ego_envelope(obs.ego, v5._CONFIG, "actual_v1")
    current = state.advance(obs, ego)
    assert current == state.advance(obs, replace(ego, rho=.5, sigma=.15))
    travel = .30*speed - .5*accel*.30**2
    assert len(current.history) == 6 and current.age_distance_m == pytest.approx(travel)
    locus, = current.loci
    assert locus.s_near == pytest.approx(2.25 + 25. - travel - .05)
    assert locus.s_far == pytest.approx(2.25 + 25. + 5.5 + .05)
    coast = _advance_locus(current, 7, speed=speed)
    assert coast.loci[0].s_near == pytest.approx(locus.s_near - DT*speed)


def test_repeated_stationary_edge_constrains_feasible_age_without_restarting_clock():
    from hegel_contingency.locus_arrival import ArrivalState

    state = ArrivalState()
    for tick in range(7):
        state = _advance_locus(state, tick, v5._track("occluder", 20., 3.5))
        assert len(state.loci) == 1 and state.loci[0].first_seen_ns == 0
    # A six-tick repeated measurement at 10 m/s pins the current gap at
    # 17 m to within the edge tolerance. The upper endpoint cannot stay at 20.
    locus, = state.loci
    assert (locus.s_near - 2.25, locus.s_far - 2.25 - 5.5) == pytest.approx((16.95, 17.05))


@pytest.mark.parametrize("sign", [-1, 1])
def test_hidden_crossing_clock_advances_and_retains_late_starts(sign):
    from hegel_contingency.locus_arrival import ArrivalState

    track = v5._track("occluder", 24., 3.5*sign)
    first = _advance_locus(ArrivalState(), 10, track, speed=0.)
    again = _advance_locus(first, 11, track, speed=0.)
    assert first.loci[0].onset_ns == again.loci[0].onset_ns == 200_000_000
    bank = first.hidden_sweeps()
    assert {abs(o.v_y) for o in bank} == {1.5, 2.8, 3.2, 6., 8.}
    width = first.loci[0].s_far - first.loci[0].s_near - 5.5
    for old, new in zip(bank, again.hidden_sweeps(), strict=True):
        assert sign * old.v_y < 0.
        # Remove range and onset uncertainty to recover the physical footprint.
        span, breadth = (.8, .8) if abs(old.v_y) < 6. else (2., 4.5)
        assert old.s_hi - old.s_lo - width == pytest.approx(span)
        assert old.y_hi - old.y_lo - .60*abs(old.v_y) == pytest.approx(breadth)
        leading = "y_lo" if sign > 0 else "y_hi"
        assert getattr(new, leading) - getattr(old, leading) == pytest.approx(old.v_y * DT)
    # An indefinite hold cannot grow the past sweep without bound or
    # declare the still-occluded lane empty when the oldest start exits.
    held = _advance_locus(again, 300, speed=0.)
    assert held.hidden_sweeps() == _advance_locus(held, 5000, speed=0.).hidden_sweeps()
    assert all(o.y_lo < 0. < o.y_hi for o in held.hidden_sweeps())


@pytest.mark.parametrize("verify", [lattice.evaluate_backward_library, lattice.evaluate_forward_library])
def test_disconnected_arrival_actions_and_no_acceleration_credit(verify):
    # The 8 m/s car overlaps the straight ego from 3.25 through 4.0625 s.
    # The 3.2 m/s pedestrian has a separate, slightly later exit.
    ego = lattice.KinematicEnvelope(v0=16., lane_verifier_version="actual_v1")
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
    assert stop.continuation_mode == "STOP" and stop.front_margin == pytest.approx(1.61536924)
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
        for tick in range(30, 69):
            applied = fifo.popleft()
            rears = (rear + 6., rear) if tick >= 64 else ()
            obs = v5._approach(tick, gap, 3.85, speed=speed, accel=accel, rears=rears)
            if rears:
                assert executor.machine.phase == ManeuverPhase.COMMITTED
                assert executor.preparation.protective_decel_mps2 is not None
                assert executor.preparation.execution_envelope.brake_lower_mps2 == pytest.approx(3.65)
                assert len(executor._hidden_sweeps()) >= 5
                samples.append((executor.snapshot_state(), obs, applied))
            receipt = v5._step(executor, obs, base=base, applied=applied)
            fifo.append(receipt.u_selected)
            accel = 3. * applied.throttle - 3.65 * applied.brake
            travel = DT * (speed + .5 * DT * accel)
            gap -= travel
            speed += DT * accel
            if rears:
                rear += travel - 13. * DT
                assert executor.route_status == "REQUEST" and executor._bound
                assert executor.rear_feasible and executor.protective_handoff_mode == "BOUNDED_DECEL"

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


def _executor(**switches):
    return arms.UnifiedContingencyExecutor(
        "HEGEL_TREE", v5._CONFIG, library_version="v3", monitor_version="predictive_v1",
        lane_verifier_version="actual_v1", **dict(_FULL, **switches))


def test_s1_delayed_stationary_trap_escalates_while_backup_is_available(tmp_path):
    """Run the same synthetic crossing with six-tick sensor and actuator delays."""
    speed0, gap, y = 14.5, 33.5, 3.85
    # A 0.8 m pedestrian beyond the parked box occupies the lane at tick 64.
    # Coordinates are travel of the ego front from its initial position.
    near = gap + 5.5 + 1.
    far = near + .8 + 4.5
    entry = 64 * DT - (.9 + .4 - 1.2) / 2.8
    exit_s = 64 * DT + (.9 + .4 + 1.2) / 2.8
    assert speed0 * entry > far  # uninterrupted coasting would have cleared first

    def run(policy):
        e = v5._ready_tree(tmp_path, action=dict(v5._FIRM, duration="EARLY"), wait_mode="masked_wait", **policy)
        speed, x, accel = speed0, 0., 0.
        fifo = [_COAST] * 6
        history = [-speed * t * DT for t in range(6, 0, -1)]
        positions, levels = [], []
        for k in range(84):
            positions.append(x)
            history.append(x)
            observed = history[k]
            front = []
            if gap - observed >= -4.5:
                front.append(v5._track("occluder", max(0., gap - observed), y))
            if k >= 60 and observed <= far:
                front.append(v5._track("pedestrian", max(0., near - observed), 1.2 - 2.8 * DT * (k-6-64), 2.8))
            obs = v5._observation(*front, tick=k+30, speed_mps=speed, accel_mps2=accel)
            previous = e.preparation
            receipt = e.evaluate(obs, _COAST)
            if e.preparation:
                q = e.preparation
                levels.append(q.contract.delta_v + (q.revision.delta_v if q.revision else 0.))
            if k == 6:
                assert e.selected_contract_id == "dv2/y0/early"
            if k == 7 and policy is _FULL:
                decision = e._revision_decision
                assert decision.keep_eval.reason == "front" and decision.keep_eval.front_margin < 0.
                assert decision.activate and decision.best_eval.front_margin > 0.
                assert 5.5 <= decision.best_eval.target.delta_v <= 8.
                assert e.revision_applied and e.tree.ownership.revision_count == 1
                envelope = e.preparation.execution_envelope
                assert envelope.owner_epoch == previous.execution_envelope.owner_epoch
                assert envelope.authority_mode == "degraded_escalated"
                assert e._executable_stop_clear(obs, v5._scene(obs), receipt.u_selected,
                                                front_stop_decel=envelope.brake_lower_mps2)
            fifo.append(receipt.u_selected)
            applied = fifo.pop(0)
            e.advance(applied)
            accel = 3. * applied.throttle - 3.65 * applied.brake
            x += DT * (speed + .5 * DT * accel)
            speed += DT * accel
            assert speed > 0.
        return positions, max(levels)

    for policy in (v5._V42, v5._V5_FULL):
        positions, peak = run(policy)
        assert peak <= 3. and near < positions[64] < far
    positions, peak = run(_FULL)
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


def test_benign_release_cuts_fixed_horizon_burden_without_delaying_braking():
    from hegel_contingency.tree_telemetry import compute_legacy_profile_burden

    def run(early):
        e = _benign_owner(early)
        speed, x, accel = 6., 0., 0.
        fifo = [_COAST] * 6
        release = None
        motion = []
        for tick in range(1, 96):
            obs = v5._approach(tick, 33.-x, 3.2, speed, accel)
            receipt = e.evaluate(obs, _COAST)
            fifo.append(receipt.u_selected)
            applied = fifo.pop(0)
            e.advance(applied)
            if e.machine.phase == ManeuverPhase.RECOVERING and release is None:
                release = tick
                assert e._recovery_envelope.brake_lower_mps2 == 3.65
            accel = -3.65 * applied.brake
            x += DT * (speed + .5*DT*accel)
            speed += DT * accel
            motion.append((accel, speed))
        assert all(a == 0. for a, _ in motion[87:]) and all(c.brake == 0. for c in fifo)
        return release, compute_legacy_profile_burden([(0., 6.)] * 87, motion)

    old_tick, old_cost = run(False)
    new_tick, new_cost = run(True)
    assert (old_tick, new_tick) == (50, 1)
    assert old_cost - new_cost >= .0522 and (old_cost - new_cost) / old_cost >= .0123
    print(f"Benign 87-tick c_n, timer {old_cost:.9f}, preview {new_cost:.9f}")


@pytest.mark.parametrize("bounded", [False, True])
def test_verified_ramp_revalidates_and_aborts_on_new_threat(bounded):
    e = _benign_owner(bounded=bounded)
    prep = e.preparation
    obs = v5._approach(1, 33., 3.2, 6., 0.)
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
    assert e._arrival_state.loci[0].first_seen_ns == obs.decision_ns
    assert restored.snapshot_state() == e.snapshot_state()



@pytest.mark.parametrize("sensor", ["front", "speed", "rear", "lidar"])
def test_preview_fails_closed_on_stale_packet(sensor):
    e = _benign_owner()
    obs = v5._approach(1, 33., 3.2, 6., 0.)
    stale = replace(obs, packets=tuple(p for p in obs.packets if p.sensor != sensor))
    assert not e._preview_early_handback(stale, _COAST, v5._scene(obs), e.preparation)


def test_second_prefix_stop_vetoes_safe_first_and_base():
    # The ramp is a coast. BASE clears this late crossing before entry, and
    # braking after one tick stops at 9.90 m. Two ticks reach 10.35 m.
    e = _executor(enable_v52_arrival_window=False, enable_v52_shared_profile=False,
                  enable_v5_hidden_physics=False)
    e.machine.phase = ManeuverPhase.COMMITTED
    prep = arms._Preparation(lattice.GRID[0], 0, 9., 0., 0.)
    obs = v5._approach(1, 3.7, 3.5, 9., 0.)
    hidden = lattice.CorridorObstacle(12.45, 13.25, -.4, .4, t_onset=2., t_clear=3.)
    scene = replace(v5._scene(obs), obstacle=hidden)
    assert 9.*2. > hidden.s_hi + 2.35
    assert e._executable_stop_clear(obs, scene, _COAST)
    assert not e._preview_early_handback(obs, _COAST, scene, prep)
    assert e._preview_early_handback(obs, _COAST, replace(
        scene, obstacle=replace(hidden, s_lo=14.1, s_hi=14.9)), prep)


def test_preview_checks_side_lane_and_retained_ghost_with_follower():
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
    assert not e._preview_early_handback(obs, _COAST, None, e.preparation)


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


def test_drop_out_cannot_consume_last_unowned_stop():
    e = _executor()
    seen = v5._approach(1, 8.5, 3.2, 8., 0.)
    assert v5._step(e, seen, base=_COAST).u_selected == _COAST
    assert v5._step(e, v5._observation(tick=2, speed_mps=8.), base=_COAST).u_selected == _COAST
    absent = v5._observation(tick=3, speed_mps=8.)
    assert v5._step(e, absent, base=_COAST).u_selected.brake > 0.
    assert e.emergency_active and e._arrival_state.loci



def test_delayed_revision_cannot_spend_the_last_executable_stop(tmp_path):
    e = v5._ready_tree(tmp_path, action=dict(v5._FIRM, duration="EARLY"), wait_mode="masked_wait", **_FULL)
    base = Command(.7, 0., 0.)
    v5._step(e, v5._approach(30, 33.5, 3.2, speed=14.5, accel=0.), base=base)
    assert e.selected_contract_id == "dv2/y0/early"
    obs = v5._approach(31, 32.775, 3.2, speed=14.5, accel=0.)
    with patch.object(arms, "evaluate_owned_revision_bank", wraps=rv.evaluate_owned_revision_bank) as bank:
        receipt = v5._step(e, obs, base=base)
    kwargs = dict(bank.call_args.kwargs)
    assert kwargs.pop("max_hidden_wait_s") == 0.
    # Both waiting periods would appear competitive without the queued
    # weak-brake STOP check. No change to the activation threshold is needed.
    unconstrained = rv.evaluate_owned_revision_bank(*bank.call_args.args, **kwargs)
    assert unconstrained.j_wait > 0. and not unconstrained.activate
    assert e._revision_decision.keep_eval.reason == "front" and e._revision_decision.j_wait == 0.
    assert e.revision_applied and e.selected_contract_id == "dv5.5/y0/yield"
    assert e._executable_stop_clear(obs, v5._scene(obs), receipt.u_selected, front_stop_decel=3.65)
