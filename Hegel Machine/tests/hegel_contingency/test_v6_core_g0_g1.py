"""Offline V6 G0 execution fidelity and G1 matched physical twins."""

import ast
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest

from hegel_contingency.track_n_vad import (
    VadContingencyAdapter, VadPIDController, modulate_vad_trajectory,
)
from hegel_contingency.v6 import (
    BrakingPlantEnvelope, CandidateAction, ControlCommand, DirectControlPreviewer,
    EgoStateV6, MapPolylineV6, OBB, ObservationV6, PreventiveContract, TrackV6,
    V6TickReceipt, VadNativePreviewer, VisibleShield, launch_speed_cap, motion_hypotheses,
    obb_signed_distance, observation_digest, retime_polyline_arclength, rollout_bank,
    sample_path_pose_and_curvature, swept_obb_clearance, vad_detections_to_tracks_v6,
    validate_observation_v6, verify_rollouts,
)
from hegel_contingency.v6.preparation_value import V6Controller, _physical_veto


ROOT = Path(__file__).resolve().parents[2]


def test_g0_python38_boundary():
    modules = sorted((ROOT / "src/hegel_contingency/v6").glob("*.py"))
    assert len(modules) >= 9
    for path in modules:
        tree = ast.parse(path.read_text(encoding="utf8"), filename=str(path), feature_version=(3, 8))
        # Several post-3.8 annotations and dataclass flags also parse as
        # valid 3.8 expressions, then fail when the module is imported.
        for node in ast.walk(tree):
            if isinstance(node, ast.keyword):
                assert node.arg not in ("slots", "kw_only"), path
            if isinstance(node, ast.Name):
                assert node.id != "KW_ONLY", path
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
                assert node.value.id not in ("list", "dict", "set", "tuple", "frozenset"), path
            ann = getattr(node, "annotation", None) or getattr(node, "returns", None)
            if ann is not None:
                assert not any(isinstance(x, ast.BitOr) for x in ast.walk(ann)), path


def test_g0_pinned_turn19_files_even_without_git():
    receipts = ROOT / "docs/hegel_contingency/turn19_receipts"
    manifest = json.loads((receipts / "turn19_receipts_manifest.json").read_bytes())
    raw = (receipts / "b2d_n_external_registration_v1.json").read_bytes()
    pin = "998b1e65043a7256a2eecd8231f1aedacfaa7fc1fd79a230f3d7053a9a24c211"
    assert manifest["b2d_n_external_registration_v1_sha256"] == sha256(raw).hexdigest() == pin
    registration = json.loads(raw)
    paths = dict(registration["frozen_controller_digests"])
    for directory, name in (("src", "track_n_vad.py"), ("scripts", "b2d_external_eval.py")):
        paths[directory + "/hegel_contingency/" + name] = registration["adapter_digests"][name]
    for path, expected in paths.items():
        assert sha256((ROOT / path).read_bytes()).hexdigest() == expected, path


@pytest.mark.skipif(shutil.which("git") is None, reason="git unavailable, SHA-256 gate still runs")
def test_g0_git_freeze():
    script = ROOT / "scripts/hegel_contingency/check_freeze.py"
    result = subprocess.run([sys.executable, str(script)], cwd=ROOT, check=True,
                            text=True, capture_output=True)
    assert result.stdout.startswith("PASS")


def test_g0_direct_exact_once_and_eligible_bank():
    obs = ObservationV6(native_command=(.5, 0., -.65))
    preview = DirectControlPreviewer()
    extra = CandidateAction("preventive", ControlCommand(.1, 0., -.5))
    bank = preview.preview(obs, v_cap=.1, preventive=(extra,))
    assert [a.action_id for a in bank] == [
        "a_base", "a_coast", "a_soft", "a_medium", "a_firm", "a_stop", "a_creep", "preventive"]
    assert bank[0].command.as_tuple() == obs.native_command
    assert bank[1].command == ControlCommand(0., 0., -.65)
    assert [a.command.brake for a in bank[2:6]] == [.25, .5, .75, 1.]
    assert all(a.command.steer == -.65 for a in bank[:-1])
    assert bank[6].target_speed_mps == .1
    assert preview.u_feedback is None
    with pytest.raises(ValueError):
        preview.commit(replace(bank[3]))
    assert preview.commit(bank[3]) == bank[3].command == preview.u_feedback
    with pytest.raises(ValueError):
        preview.commit(bank[0])
    with pytest.raises(ValueError):
        preview.preview(obs)
    assert ControlCommand(1.1, -.1, -2.).as_tuple() == (1., 0., -1.)
    with pytest.raises(ValueError):
        ControlCommand(0., math.nan, 0.)
    for base in ((0., 0., 0.), (0., .5, 0.), (.5, .01, 0.)):
        actions = DirectControlPreviewer().preview(replace(obs, native_command=base))
        assert all(a.action_id != "a_creep" for a in actions)


def test_g0_vad_native_feedback_and_only_selected_pid_transition():
    class NativeFloatControl(SimpleNamespace):
        def __setattr__(self, field, value):
            if field in ("throttle", "brake", "steer"):
                value = float(np.float32(value))
            super().__setattr__(field, value)

    agent = SimpleNamespace(pidcontroller=VadPIDController(), prev_control_cache=[],
                            prev_control=NativeFloatControl(throttle=0., brake=0., steer=0.))
    adapter = VadContingencyAdapter(agent)
    target = (4., 4.)
    preview = VadNativePreviewer(adapter, target_vad_xy=target, trajectory_dtype=np.float32)
    reference = VadPIDController()
    path = np.array([(2. * i, 0.) for i in range(1, 7)], dtype=np.float32)
    speed = 3.875
    for tick, name in enumerate(("a_base", "a_soft", "a_base")):
        before = adapter.controller_memory_digest
        base = preview.preview_base(path, speed)
        obs = ObservationV6(
            decision_ns=tick*50_000_000, decision_frame=tick, capture_frame=tick,
            ego=EgoStateV6(speed_mps=speed), native_trajectory_xy=path, native_command=base,
            native_controller_state_digest=before)
        with pytest.raises(ValueError):
            preview.preview(replace(obs, native_controller_state_digest="stale"))
        bank = preview.preview(obs, preventive=(PreventiveContract(1., .35, .6),))
        assert before == adapter.controller_memory_digest
        assert len(agent.prev_control_cache) == tick
        assert bank[0].command == base
        selected = next(a for a in bank if a.action_id == name)
        # The independent controller advances once. The second tick caps
        # speed at 3.575 m/s, yielding a different PID error from base.
        if name == "a_soft":
            plan = np.array([(0., i * .5 * (speed - .30)) for i in range(1, 7)])
            assert selected.command == ControlCommand(0., .25, base.steer)
        else:
            plan = path[:, ::-1].copy()
        steer, throttle, brake, _ = reference.control_pid(plan, speed, target)
        if name == "a_base":
            expected = tuple(float(np.float32(x)) for x in (throttle, brake, steer))
            assert base.as_tuple() == expected
        issued = preview.commit(selected)
        assert selected.command == issued == preview.u_feedback
        for feedback in (adapter.prev_control, agent.prev_control_cache[-1],
                         adapter.last_receipt.u_applied):
            assert (feedback.throttle, feedback.brake, feedback.steer) == issued.as_tuple()
        assert len(agent.prev_control_cache) == tick + 1
        for attr in ("turn_controller", "speed_controller"):
            actual, expected = getattr(adapter.pidcontroller, attr), getattr(reference, attr)
            assert actual._window == expected._window
            assert (actual._min, actual._max) == (expected._min, expected._max)
        after = adapter.controller_memory_digest
        with pytest.raises(ValueError):
            preview.commit(selected)
        assert adapter.controller_memory_digest == after


def test_g0_turn20_quarter_circle_preserves_the_polyline():
    theta = np.arange(1, 7) * math.pi / 12
    radius = 6.
    vad = radius * np.column_stack((1. - np.cos(theta), np.sin(theta)))
    legacy = modulate_vad_trajectory(vad, delta_v=4.5, lateral=0., duration_fraction=1.)
    contract = PreventiveContract(4.5, 0., 1.)
    actual = retime_polyline_arclength(vad, contract, frame="vad")

    def radial_error(path):
        return np.abs(np.hypot(path[:, 0] - radius, path[:, 1]) - radius).max()

    assert radial_error(legacy) == pytest.approx(2.812, abs=.001)
    assert radial_error(actual) <= .0513
    polar_angle = np.arctan2(actual[:, 1], radius - actual[:, 0])
    assert np.all(np.diff(polar_angle, prepend=0.) >= 0.)
    vertices = np.vstack(((0., 0.), vad))
    steps = np.linalg.norm(np.diff(vertices, axis=0), axis=1)
    arc = np.r_[0., np.cumsum(steps)]
    z = np.arange(7) / 6.
    loss = 4.5 * 3. * np.diff(2.5*z**4 - 3*z**5 + z**6)
    progress = np.cumsum(np.maximum(0., steps - loss))
    assert progress[0] > 0. and np.all(np.diff(progress) >= 0.)
    for axis in (0, 1):
        np.testing.assert_allclose(actual[:, axis], np.interp(progress, arc, vertices[:, axis]))
    explicit = retime_polyline_arclength(vertices[:, ::-1], contract)
    np.testing.assert_allclose(explicit[0], 0.)
    np.testing.assert_allclose(explicit[1:, ::-1], actual)
    x, y, _, curvature = sample_path_pose_and_curvature(vad[:, ::-1], progress)
    np.testing.assert_allclose(np.column_stack((y, x)), actual)
    np.testing.assert_allclose(curvature, 1. / radius, rtol=.005)


def test_g0_retimer_caps_profiles_pauses_and_rightward_offset():
    path = np.array(((2., 0.), (2., 0.), (4., 0.), (4., 2.)))
    np.testing.assert_allclose(retime_polyline_arclength(path, [2., 1., 8., 0.]),
                               [[1., 0.], [1., 0.], [1., 0.], [3., 0.]])
    np.testing.assert_allclose(retime_polyline_arclength(path, v_cap=1.)[:, 0],
                               [.5, .5, 1., 1.5])
    offset = retime_polyline_arclength(path, 0., .25)
    np.testing.assert_allclose(offset[[0, -1]], [[2., .25], [3.75, 2.]])
    np.testing.assert_allclose(
        retime_polyline_arclength(path[:, ::-1], 0., .25, frame="vad")[:, ::-1], offset)
    np.testing.assert_array_equal(retime_polyline_arclength(np.zeros((6, 2)), 1.), np.zeros((6, 2)))
    for wrong in (-1., [1., 2.], math.inf):
        with pytest.raises(ValueError):
            retime_polyline_arclength(path, wrong)


def test_g0_causal_wire_roundtrip_and_fail_closed_validation():
    obs = ObservationV6(
        capture_frame=1, decision_frame=2, decision_ns=100, measurement_age_s=.05,
        tracks=(TrackV6(center_xy=(-.5, -2.)),),
        map_polylines=(MapPolylineV6(((0., -1.), (5., -1.)), "boundary"),),
        native_command=(.1, 0., -.125), native_trajectory_xy=((.5, 0.), (1., -.1)),
        ego_pose_history=((.1, 0., 0., 2.),), applied_command_history=((.1, 0., -.125),))
    payload = obs.to_dict()
    decoded = ObservationV6.from_dict(json.loads(json.dumps(payload)))
    assert decoded == obs and decoded.schema == "hc-ipc/2"
    assert observation_digest(decoded) == validate_observation_v6(obs, 99, 0)
    for change in (dict(capture_frame=3), dict(decision_ns=99), dict(decision_ns=98),
                   dict(capture_frame=0), dict(measurement_age_s=-.1), dict(schema="hc-ipc/1"),
                   dict(native_command=(0., 0., math.nan)), dict(decision_frame=True)):
        with pytest.raises(ValueError):
            validate_observation_v6(replace(obs, **change), 99, 1)
    for change in (dict(extra=0), dict(ego=dict(payload["ego"], width_m=-1.)),
                   dict(tracks=[dict(payload["tracks"][0], velocity_valid=True)]),
                   dict(ego_pose_history=[[0., 0., math.inf, 0.]])):
        with pytest.raises(ValueError):
            ObservationV6.from_dict(dict(payload, **change))


def test_g0_vad_taxonomy_signed_tracks_and_unknown_velocity():
    box = [-1., -2., 0., 2., 4.8, 1.5, -math.pi + .25, -3., 8.]
    tracks, cones = vad_detections_to_tracks_v6([box]*9, [.9]*9, list(range(9)))
    assert cones == 1
    assert [t.classification for t in tracks] == [
        "vehicle", "vehicle", "vehicle", "cyclist", "pedestrian"]
    assert [t.occluder_capable for t in tracks] == [True, True, True, False, False]
    assert all(t.center_xy == pytest.approx((-2.39, -1.)) and t.velocity_xy == (8., -3.)
               for t in tracks)
    assert all(t.yaw_rad == pytest.approx(.25) for t in tracks)
    assert (tracks[0].length_m, tracks[0].width_m) == (4.8, 2.)
    missing, _ = vad_detections_to_tracks_v6([box[:7]], [.35], [0])
    assert not missing[0].velocity_valid
    unknown = motion_hypotheses(missing[0], [0., 1.])
    assert all(m.name != "stationary" for m in unknown)
    assert any(m.margin[1] > m.margin[0] for m in unknown)
    measured = TrackV6(velocity_xy=(0., 0.))
    assert "stationary" in {m.name for m in motion_hypotheses(measured, [0., 1.])}
    with pytest.raises(ValueError):
        TrackV6(velocity_xy=None, velocity_valid=True)


def test_g0_nonanticipativity_and_exact_base_receipt():
    prefix = tuple(ObservationV6(
        capture_frame=i, decision_frame=i, decision_ns=i*50_000_000,
        ego=EgoStateV6(speed_mps=3.), native_command=(.3125, 0., -.0)) for i in range(3))

    def replay(future):
        shield = VisibleShield()
        scene = prefix + (replace(prefix[-1], capture_frame=3, decision_frame=3,
                                  decision_ns=150_000_000, tracks=future),)
        return [shield.tick(o) for o in scene]

    clear = replay(())
    blocked = replay((TrackV6(center_xy=(4., 0.), velocity_xy=(0., 0.)),))
    assert clear[-1].observation_digest != blocked[-1].observation_digest
    for obs, a, b in zip(prefix, clear, blocked):
        assert a.digest == b.digest == replace(a, shield_ms=a.shield_ms + 1.).digest
        assert V6TickReceipt.from_dict(a.to_dict()).digest == a.digest
        assert a.shield_status == "BASE_PASS" and not a.overlay_override
        assert a.u_verified == a.u_issued == a.u_feedback == b.u_issued
        assert tuple(map(float.hex, a.u_issued.as_tuple())) == tuple(map(float.hex, obs.native_command))
        assert len(a.opportunity_chain) == 9
        with pytest.raises(ValueError):
            replace(a, overlay_override=True)
        with pytest.raises(ValueError):
            replace(a, u_issued=ControlCommand(0., 1., 0.))


def test_g0_obb_signed_distance_rotated_contact_and_diagonal_separation():
    ego = OBB((0., 0.), 0., 4., 2.)
    for gap in (-.2, 0., .7):
        rotated = OBB((2. + math.sqrt(2.) + gap, 0.), math.pi / 4., 2., 2.)
        assert obb_signed_distance(ego, rotated) == pytest.approx(gap, abs=1e-12)
        assert obb_signed_distance(rotated, ego) == pytest.approx(gap, abs=1e-12)
    diagonal = OBB((4., 5.), 0., 2., 2.)
    assert obb_signed_distance(ego, diagonal) == pytest.approx(math.sqrt(10.))


def test_g0_continuous_translation_and_rotation_between_50ms_samples():
    ego = OBB((0., 0.), 0., 4., 2.)
    # A thin pedestrian clips the corner at the first quarter of the
    # interval. Even an unconditional midpoint check would miss the hit.
    start = OBB((2.021, .969), 0., .01, .01)
    end = replace(start, center_xy=(1.921, 1.069))
    mid = replace(start, center_xy=(1.971, 1.019))
    assert all(obb_signed_distance(ego, b) > 0. for b in (start, mid, end))
    assert swept_obb_clearance(ego, ego, start, end) < 0.
    assert swept_obb_clearance(ego, ego, start, end, max_depth=0) <= 0.
    person = TrackV6(center_xy=start.center_xy, length_m=.01, width_m=.01,
                     velocity_xy=(-2., 2.), classification="pedestrian")
    stopped = EgoStateV6(length_m=4., width_m=2.)
    bank = rollout_bank(stopped, (), (ControlCommand(0., 1., 0.),), BrakingPlantEnvelope())
    assert verify_rollouts(bank, stopped, (person,), eps_hard=0.).visible[0] < 0.
    rod = OBB((0., 0.), -math.pi / 4, 4., .2)
    turn = replace(rod, yaw_rad=math.pi / 4)
    point = OBB((1.9, 0.), 0., .1, .1)
    assert min(obb_signed_distance(p, point) for p in (rod, turn)) > 0.
    assert swept_obb_clearance(rod, turn, point, point) < 0.


def test_g0_causal_brake_bounds_fifo_and_complete_stop():
    plant = BrakingPlantEnvelope()
    assert plant.b_lower(20., 1.) == 4.2
    assert plant.b_upper(20., 1.) >= 7.
    ramp = []
    for _ in range(5):
        plant.observe(1., 7.)
        ramp.append(plant.b_lower(20., 1.))
    assert ramp == sorted(ramp) and ramp[-1] == 6. and 4.2 < ramp[2] < 6.
    plant.observe(1., 4.3)
    assert plant.b_lower(20., 1.) == 4.2
    ego = EgoStateV6(speed_mps=20.)
    fifo = ((.5, 0., 0.),) + ((0., 0., 0.),)*5
    commands = (ControlCommand(0., 1., .8), ControlCommand(1., 0., 0.))
    # Explicit legacy delay remains available for model comparisons.
    bank = rollout_bank(ego, fifo, commands, plant, delay_ticks=6)
    assert bank.t[6] == pytest.approx(.30)
    np.testing.assert_allclose(bank.speed[..., 1:7], 20.075)
    assert bank.speed[0, 0, 7] == pytest.approx(20.075 - .05 * 4.2)
    assert bank.speed[1, 0, 7] < bank.speed[0, 0, 7] < bank.speed[0, 1, 7]
    assert np.max(np.abs(np.diff(bank.steer)) * .7) <= 1.5 * bank.h + 1e-12
    assert bank.speed[0, 0, 60] > 0. and np.all(bank.speed[..., -1] == 0.)
    last_stop = bank.t[(bank.speed == 0.).argmax(axis=-1).max()]
    assert bank.t[-1] - last_stop >= 1.3 - 1e-12


def test_g0_bicycle_midpoint_geometry():
    ego = EgoStateV6(speed_mps=5., steer_actual=.5)
    bank = rollout_bank(ego, (), [ControlCommand(0., 0., .5)], BrakingPlantEnvelope(),
                        delay_ticks=0)
    distance = 5. * .05
    heading = distance * math.tan(.5 * .7) / ego.wheelbase_m
    assert bank.yaw[0, 0, 1] == pytest.approx(heading)
    assert bank.x[0, 0, 1] == pytest.approx(distance * math.cos(heading / 2.))
    assert bank.y[0, 0, 1] == pytest.approx(distance * math.sin(heading / 2.))


def _vehicle(name, x, y=0., vx=0., occluder=False):
    return TrackV6(track_id=name, center_xy=(x, y), velocity_xy=(vx, 0.),
                   classification="vehicle", occluder_capable=occluder)


def _frame(i, tracks=(), *, command=(.5, 0., 0.), speed=0., **kwargs):
    return ObservationV6(capture_frame=i, decision_frame=i, decision_ns=i*50_000_000,
                         ego=EgoStateV6(speed_mps=speed, **kwargs),
                         native_command=command, tracks=tracks)


def test_g0_stream_d_preventive_selection_and_base_priority():
    # The measured onset bound is five ticks shorter. Preserve the original
    # coast-vs-brake margin by removing 8 m/s * .25 s of free road.
    obs = _frame(0, (_vehicle("lead", 14.25),), speed=8.)
    proposal = CandidateAction("preventive_brake", ControlCommand(0., .20, 0.))
    chain = dict(observed=True, occluder=True, conflict=True, reachable=True)
    shield = VisibleShield()
    safe = VisibleShield().tick(replace(obs, tracks=()), preventive=(proposal,))
    assert safe.selected_action_id == "a_base" and not safe.overlay_override
    assert safe.opportunity_chain["verified"] and not safe.opportunity_chain["selected"]
    chosen = shield.tick(obs, preventive=(proposal,), opportunity_chain=chain)
    assert all(chosen.opportunity_chain.values())
    assert chosen.selected_action_id == proposal.action_id
    assert chosen.u_issued == chosen.u_feedback == proposal.command
    assert chosen.min_visible_clearance_m > 0.
    assert chosen.first_rejection_reason_by_candidate["a_coast"].startswith("visible/")
    with pytest.raises(ValueError):
        shield.tick(obs)


def test_g0_map_boundary_limits_the_swept_stop():
    obs = _frame(0, speed=6., geometry_source="map")
    boundary = MapPolylineV6(((7.5, -3.), (7.5, 3.)), "boundary")
    assert VisibleShield().tick(obs).shield_status == "BASE_PASS"
    tick = VisibleShield().tick(replace(obs, map_polylines=(boundary,)))
    assert tick.first_rejection_reason_by_candidate["a_base"] == "road/boundary"
    assert tick.shield_status == "SHIELD_MODULATED" and tick.u_issued.brake > 0.


def test_g0_native_stop_follows_the_bend_but_still_checks_transverse_walls():
    # A straight 0.25 s prefix (one onset tick plus pulse), then a 90 degree turn.
    theta = np.arange(19) * math.pi / 36

    def arc(radius):
        return np.column_stack((2. + radius*np.sin(theta), 6. - radius*np.cos(theta)))

    outer, inner = arc(7.75), arc(4.25)
    curbs = tuple(MapPolylineV6(points, "boundary") for points in (outer, inner))
    obs = replace(_frame(0, speed=6., geometry_source="map"),
                  route_waypoints_local=arc(6.), map_polylines=curbs)
    offset = CandidateAction("offset", ControlCommand(.5, 0., -.3))
    tick = VisibleShield().tick(obs, preventive=(offset,))
    assert tick.shield_status == "BASE_PASS"
    assert tick.first_rejection_reason_by_candidate == {"offset": "road/boundary"}
    # A wall at 60 degrees catches only the route-following stop. The
    # straight extrapolation would pass entirely to the left of this wall.
    wall = MapPolylineV6((outer[12], inner[12]), "boundary")
    blocked = VisibleShield().tick(replace(obs, map_polylines=(wall,)))
    assert blocked.first_rejection_reason_by_candidate["a_base"] == "road/boundary"
    assert blocked.u_issued.brake > 0.


def test_g0_short_bicycle_stop_checks_transverse_wall_after_prefix():
    theta = np.linspace(0., math.pi/2, 21)

    def arc(radius):
        return np.column_stack((radius*np.sin(theta), 3.5 - radius*np.cos(theta)))

    # The wall at 54 degrees clears the committed prefix. Even the longest
    # weak-plant stop travels under 1.33 m, below the route handoff at 1.5 m.
    wall = MapPolylineV6((arc(1.75)[12], arc(5.25)[12]), "boundary")
    obs = replace(_frame(0, speed=1.95, command=(1., 0., .5), geometry_source="map"),
                  route_waypoints_local=arc(3.5), map_polylines=(wall,))
    tick = VisibleShield().tick(obs)
    assert tick.first_rejection_reason_by_candidate["a_base"] == "road/boundary"
    assert "a_stop" not in tick.first_rejection_reason_by_candidate
    assert tick.shield_status == "SHIELD_MODULATED" and tick.u_issued.brake > 0.

    stationary = VisibleShield().tick(replace(obs, ego=replace(obs.ego, speed_mps=0.)))
    assert stationary.shield_status == "BASE_PASS"
    assert "a_stop" not in stationary.first_rejection_reason_by_candidate


def test_g0_native_map_corridor_does_not_freeze_painted_edges_but_blocks_v6_offsets():
    # Native lane-keeping steering is not deadlocked by painted lane stripes,
    # while any V6-proposed steering offset leaving the lane is rejected.
    obs = replace(
        _frame(0, command=(.5, 0., .3), speed=6., steer_actual=.3, geometry_source="map"),
        route_waypoints_local=((20., 0.),),
    )
    offset = CandidateAction("offset_out", ControlCommand(.5, 0., .45))
    tick = VisibleShield().tick(obs, preventive=(offset,))
    assert tick.shield_status == "BASE_PASS"
    assert tick.first_rejection_reason_by_candidate.get("offset_out") == "road/boundary"


def test_g1_aligned_rear_follower_never_vetoes_non_braking_forward_launch():
    # The follower closes the initial bumper gap during the launch and fallback.
    tailgater = _vehicle("rear_close", -4.95, vx=0.5)
    obs = _frame(0, (tailgater,), command=(0.8, 0.0, 0.0), speed=0.0)
    tick = VisibleShield().tick(obs)
    assert tick.shield_status == "BASE_PASS"
    assert tick.u_issued.throttle == 0.8 and tick.u_issued.brake == 0.0
    assert tick.min_rear_clearance_m < 0.
    assert tick.first_rejection_reason_by_candidate["a_stop"] == "rear/rear_close/rear_follower"


@pytest.mark.parametrize("kind, velocity", [
    ("vehicle", (.2, 0.)), ("vehicle", None),
    ("pedestrian", (1., 0.)), ("cyclist", (2., 1.5)),
])
def test_g1_non_followers_inside_rear_buffer_veto_launch(kind, velocity):
    actor = TrackV6(track_id="close", center_xy=(-4.82, 0.), classification=kind,
                    velocity_xy=velocity)
    tick = VisibleShield().tick(_frame(0, (actor,), command=(.8, 0., 0.)))
    assert tick.first_rejection_reason_by_candidate["a_base"].startswith("visible/close/")


def test_g1_right_turn_rear_corner_swing_into_parked_vehicle_vetoes_base():
    # Straight travel clears the parked car. Steering right swings the left
    # rear corner across the 24 cm gap during the unbraked command and stop.
    parked = _vehicle("parked", -2.4, -2.24)
    straight = _frame(0, (parked,), command=(.8, 0., 0.), speed=.75)
    assert VisibleShield().tick(straight).shield_status == "BASE_PASS"
    turning = _frame(0, (parked,), command=(.8, 0., .8), speed=.75, steer_actual=.8)
    tick = VisibleShield().tick(turning)
    assert tick.first_rejection_reason_by_candidate["a_base"] == "visible/parked/stationary"
    assert tick.shield_status == "SHIELD_MODULATED"
    assert tick.u_issued.brake > 0. and tick.min_visible_clearance_m > 0.


def test_g1_distant_crossing_car_in_rear_padding_tail_does_not_block_standstill():
    # A crossing car 22 m laterally away (2.75 s at 8 m/s) lies beyond the 1.0 s
    # standstill launch horizon even if a fast rear follower extends bank.t to 4 s.
    crosser = TrackV6(track_id="far_cross", center_xy=(2.0, 22.0), yaw_rad=-math.pi / 2.0,
                      velocity_xy=(0.0, -8.0), classification="vehicle")
    rear = _vehicle("fast_rear", -35.0, 0.0, vx=12.0)
    obs = _frame(0, (crosser, rear), command=(0.8, 0.0, 0.0), speed=0.0)
    tick = VisibleShield().tick(obs)
    assert tick.shield_status == "BASE_PASS"


def test_g0_invalid_lane_geometry_forbids_v6_offsets_without_freezing_native():
    obs = _frame(0, command=(0.8, 0.0, 0.0), speed=0.0, geometry_source="map", geometry_valid=False)
    offset = CandidateAction("offset_left", ControlCommand(0.5, 0.0, -0.25))
    tick = VisibleShield().tick(obs, preventive=(offset,))
    assert tick.shield_status == "BASE_PASS"
    assert tick.first_rejection_reason_by_candidate.get("offset_left") == "road/boundary"


def test_g0_native_turn_exit_curb_graze_recovers_instead_of_deadlocking():
    # Exiting a 90-degree turn slightly wide places the right corner slightly
    # over the painted edge at k=0. Steering back toward center must pass,
    # while a V6 steering offset further toward the curb stays rejected.
    curb = MapPolylineV6(((-5., 0.95), (20., 0.95)), "boundary")
    obs = replace(
        _frame(0, command=(1.0, 0.0, -0.05), speed=0.0, right_boundary_m=0.95,
               left_boundary_m=-2.55, geometry_source="map"),
        route_waypoints_local=((10.0, -0.4), (20.0, -0.4)),
        map_polylines=(curb,),
    )
    offset = CandidateAction("offset_right", ControlCommand(0.5, 0.0, 0.25))
    tick = VisibleShield().tick(obs, preventive=(offset,))
    assert tick.shield_status == "BASE_PASS"
    assert tick.first_rejection_reason_by_candidate.get("offset_right") == "road/boundary"


def test_g0_near_origin_route_waypoint_kink_does_not_false_trigger_road_boundary():
    # A 2 cm forward waypoint with 15 cm lateral offset would make an 82-deg kink
    # if (0, 0) were connected directly to it. Straight driving must stay BASE_PASS.
    obs = replace(
        _frame(0, command=(0.5, 0.0, 0.0), speed=7.0, geometry_source="map"),
        route_waypoints_local=((0.02, -0.15), (2.02, -0.15), (4.02, -0.15), (10.02, -0.15)),
        map_polylines=(
            MapPolylineV6(((-2.0, -1.90), (20.0, -1.90)), "boundary"),
            MapPolylineV6(((-2.0, 1.60), (20.0, 1.60)), "boundary"),
        ),
    )
    tick = VisibleShield().tick(obs)
    assert tick.shield_status == "BASE_PASS"


def test_g1_hold_returns_directly_to_base_after_3_open_clear_ticks():
    shield = VisibleShield()
    lead = _vehicle("lead", 4.8 + 1.8)
    assert shield.tick(_frame(0, (lead,))).progress_state == "HOLD"
    # Lead departs cleanly (not guarded): 2 hysteresis HOLD ticks, then direct BASE.
    t1 = shield.tick(_frame(1, ()))
    t2 = shield.tick(_frame(2, ()))
    t3 = shield.tick(_frame(3, ()))
    assert t1.progress_state == "HOLD" and t1.u_issued.throttle == 0.
    assert t2.progress_state == "HOLD" and t2.u_issued.throttle == 0.
    assert t3.progress_state == "BASE" and t3.shield_status == "BASE_PASS"


def test_g0_perpendicular_crossing_car_does_not_generate_lateral_cut_in():
    # A perpendicular intersection crosser (vx=0, vy=-8) clears ego's lane via
    # constant_velocity; it must NOT get a slow lateral_cut_in parked at y=0.
    crosser = TrackV6(track_id="cross", center_xy=(10.0, 6.0), yaw_rad=-math.pi / 2.0,
                      velocity_xy=(0.0, -8.0), classification="vehicle")
    names = {m.name for m in motion_hypotheses(crosser, [0.0, 1.0, 2.0])}
    assert "constant_velocity" in names
    assert "lateral_cut_in" not in names


def test_g0_stationary_ego_before_curved_route_does_not_rotate_in_place_into_curb():
    # At v=0 before an angled route ahead, post_bank must not rotate the stopped
    # box in place onto route heading(0) and falsely reject a_base/a_stop.
    curb = MapPolylineV6(((-4.0, 1.45), (20.0, 1.45)), "boundary")
    obs = replace(
        _frame(0, command=(1.0, 0.0, 0.04), speed=0.0, right_boundary_m=1.45,
               left_boundary_m=-2.05, geometry_source="map"),
        route_waypoints_local=((4.0, 2.0), (10.0, 5.0)),
        map_polylines=(curb,),
    )
    tick = VisibleShield().tick(obs)
    assert tick.first_rejection_reason_by_candidate.get("a_stop") != "road/boundary"
    assert tick.first_rejection_reason_by_candidate.get("a_base") != "road/boundary"


@pytest.mark.parametrize("source", ["map", "perception"])
def test_g0_steer_change_checks_the_full_corridor_without_polylines(source):
    obs = _frame(0, speed=6., geometry_source=source)
    offset = CandidateAction("offset", ControlCommand(.5, 0., .3))
    tick = VisibleShield().tick(obs, preventive=(offset,))
    assert tick.shield_status == "BASE_PASS"
    assert tick.first_rejection_reason_by_candidate == {"offset": "road/boundary"}


def test_g0_perceived_paint_only_constrains_modified_steering():
    paint = MapPolylineV6(((0., .9), (20., .9)), "boundary")
    obs = replace(_frame(0, speed=6., geometry_source="perception"),
                  route_waypoints_local=((20., 0.),), map_polylines=(paint,))
    native = CandidateAction("longitudinal", ControlCommand(0., .1, 0.))
    offset = CandidateAction("offset", ControlCommand(0., .1, .01))
    tick = VisibleShield().tick(obs, preventive=(native, offset))
    assert tick.shield_status == "BASE_PASS"
    assert tick.first_rejection_reason_by_candidate == {"offset": "road/boundary"}
    shield = VisibleShield()
    standard = shield.previewer.preview(obs)
    assert _physical_veto(shield, obs, (), shield.plant, native, standard) == ""
    assert _physical_veto(shield, obs, (), shield.plant, offset, standard) == "road/boundary"


def test_g0_launch_cap_reserves_both_delay_and_braking_distance():
    b, tau, free = 4.2, .30, .1
    cap = launch_speed_cap(2., b, tau, free)
    assert cap*tau + cap**2/(2*b) == pytest.approx(free)
    assert launch_speed_cap(2., b, tau, -1.) == 0.
    assert launch_speed_cap(2., b, tau, 10.) == 1.
    assert launch_speed_cap(.4, b, tau, 10.) == .4


def test_g0_brake_evidence_requires_the_matured_pedal():
    shield = VisibleShield()
    obs = _frame(0, speed=10., accel_mps2=-7., command=(0., 1., 0.))
    # CARLA 0.9.15, turn21_carla0915_actuation_chronology.json: the last
    # issued brake is observed on the next frame. The new one is still unknown.
    shield.tick(replace(obs, applied_command_history=((0., 1., 0.),)*6 + ((0., 0., 0.),)))
    assert shield.plant.b_lower(10., 1.) == 4.2
    for i in range(1, 6):
        shield.tick(replace(obs, capture_frame=i, decision_frame=i, decision_ns=i*50_000_000))
    assert shield.plant.b_lower(10., 1.) == 6.
    shield.tick(replace(obs, capture_frame=6, decision_frame=6, decision_ns=300_000_000,
                        applied_command_history=((0., 1., 0.),)*6 + ((1., 0., 0.),)))
    assert shield.plant.b_lower(10., 1.) == 4.2


def test_turn21_brake_release_cannot_borrow_six_ticks_at_red_light():
    obs = replace(_frame(0, speed=10., accel_mps2=-4.2, wheelbase_m=2.8, geometry_source="map",
                         command=(1., 0., 0.), red_light_stop_dist_m=15.2),
                  applied_command_history=((0., 1., 0.),)*6)
    stops = [rollout_bank(obs.ego, obs.applied_command_history, (obs.native_command,),
                          BrakingPlantEnvelope(), delay_ticks=d).x[0, 0, -1] for d in (0, 1, 6)]
    assert stops == pytest.approx((15.4375, 15.3655, 15.0055))
    tick = V6Controller("full").step(obs)
    assert tick.first_rejection_reason_by_candidate["a_base"] == "terminal/red_light"
    assert tick.u_issued.as_tuple() != obs.native_command
    # Between the two measured bounds, only d=0 vetoes the release.
    between = replace(obs, ego=replace(obs.ego, red_light_stop_dist_m=15.4))
    assert VisibleShield(delay_ticks_set=(1,)).tick(between).shield_status == "BASE_PASS"
    assert "a_base" in VisibleShield().tick(between).first_rejection_reason_by_candidate


def test_turn21_onset_tick_and_immediate_plant_sweeps_are_conjoined():
    obs = _frame(0, speed=10., command=(0., 1., 0.), red_light_stop_dist_m=12.2)
    assert VisibleShield(delay_ticks_set=(0,)).tick(obs).shield_status == "BASE_PASS"
    tick = VisibleShield().tick(obs)
    assert tick.first_rejection_reason_by_candidate["a_base"] == "terminal/red_light"
    # Compare the actual selected clearances with both single-delay sweeps.
    scene = _frame(0, (_vehicle("lead", 16.25), _vehicle("rear", -28., vx=10.)), speed=8.)
    early, late, joint = (VisibleShield(delay_ticks_set=d).tick(scene)
                          for d in ((0,), (1,), (0, 1)))
    assert early.u_issued == late.u_issued == joint.u_issued
    assert joint.min_visible_clearance_m == late.min_visible_clearance_m < early.min_visible_clearance_m
    assert joint.min_rear_clearance_m == early.min_rear_clearance_m < late.min_rear_clearance_m


def test_g0_urban_50_tick_wall_clock():
    shield = VisibleShield()
    samples = []
    for i in range(55):
        tracks = (
            _vehicle("lead", 20. - .02*i, vx=6.6, occluder=True),
            _vehicle("rear", -28. + .05*i, vx=8.),
            _vehicle("parked", 13. - .35*i, -3.4, occluder=True),
            TrackV6(track_id="walk", center_xy=(15. - .05*i, -4. + .025*i),
                    velocity_xy=(0., .5), classification="pedestrian", length_m=.5, width_m=.5),
            TrackV6(track_id="bike", center_xy=(17. - .05*i, 4.), velocity_xy=(6., 0.),
                    classification="cyclist", length_m=1.8, width_m=.6),
            _vehicle("far", 75., 3., 11.), _vehicle("opposite", 60., -17., -7.),
        )
        obs = _frame(i, tracks, speed=7.)
        start = perf_counter()
        receipt = shield.tick(obs)
        elapsed_ms = 1000.*(perf_counter()-start)
        assert receipt.u_verified == receipt.u_issued == receipt.u_feedback
        if i >= 5:
            samples.append(elapsed_ms)
    median, p99 = np.percentile(samples, (50, 99))
    print("V6 urban 50 ticks median=%.3f ms p99=%.3f ms" % (median, p99))
    assert p99 <= 15.


def _parking(i, *, blocked=False):
    # A 1.80 m bumper gap and an open adjacent lane on the left.
    parked = _vehicle("parked", 2.4 + 1.8 + 2.4, occluder=True)
    tracks = (parked,)
    if blocked:
        tracks += (TrackV6(track_id="entering", center_xy=(3.6, -2.),
                           velocity_xy=(0., 1.4), length_m=.5, width_m=.5,
                           classification="pedestrian"),)
    turn = np.arange(1, 7) * math.pi/12
    route = np.column_stack((6.*np.sin(turn), -6.*(1.-np.cos(turn))))
    obs = _frame(i, tracks, command=(.5, 0., -.65), left_boundary_m=-5.25)
    return replace(obs, route_waypoints_local=route)


def test_g1_parking_exit_cleared_pulse_full_stop_then_base():
    shield = VisibleShield()
    ticks = [shield.tick(_parking(i)) for i in range(6)]
    assert [t.progress_state for t in ticks] == ["HOLD"]*2 + ["VERIFIED_PULSE"]*4
    assert all(t.u_issued.brake > 0 and t.u_issued.throttle == 0 for t in ticks[:2])
    for t in ticks[2:]:
        assert t.selected_action_id == "a_creep"
        assert t.shield_status == "VERIFIED_PULSE"
        assert 0 < t.u_issued.throttle <= .45 and t.u_issued.brake == 0
        assert t.u_issued.steer == -.65
        assert t.u_verified == t.u_issued == t.u_feedback
        assert min(t.min_visible_clearance_m, t.min_rear_clearance_m) >= 0.
    # Drain the measured one-tick onset bound plus the just-matured pedal.
    tail = [shield.tick(_frame(i)) for i in range(6, 9)]
    assert all(t.progress_state == "REASSESS" and t.u_issued.brake == 1. for t in tail[:-1])
    assert tail[-1].progress_state == "BASE" and tail[-1].shield_status == "BASE_PASS"


def test_g1_launch_past_parked_neighbor_with_receding_lead():
    # The lead starts inside the comfort buffer but opens its gap immediately.
    # The parked neighbor stays alongside even after the lead has cleared.
    tracks = (_vehicle("parked", 1., 3.4), _vehicle("departing", 6.6, vx=6.))
    shield = VisibleShield()
    ticks = [shield.tick(_frame(i, tracks)) for i in range(3)]
    assert [t.progress_state for t in ticks] == ["HOLD", "HOLD", "VERIFIED_PULSE"]
    assert ticks[-1].selected_action_id == "a_creep"
    assert ticks[-1].u_issued == ControlCommand(.45, 0., 0.)
    assert ticks[-1].min_visible_clearance_m > 0.


def test_g1_adjacent_headway_exemption_keeps_swept_contact_veto():
    ego = EgoStateV6(speed_mps=6.)
    commands = (ControlCommand(.5, 0., 0.), ControlCommand(.5, 0., .6))
    bank = rollout_bank(ego, (), commands, BrakingPlantEnvelope())
    sweep = verify_rollouts(bank, ego, (_vehicle("parked", 6., 3.4),))
    assert sweep.visible[0] > 0. and sweep.visible[1] <= 0.
    assert sweep.initial_clearance[0] > 2.25 > sweep.initial_clearance[1]
    assert sweep.peak_deficit[0] == sweep.final_deficit[0] == 0.
    assert sweep.visible_reason[1] == "visible/parked/stationary"


def test_g1_parking_exit_blocked_and_first_tick_abort():
    blocked = VisibleShield()
    for i in range(10):
        obs = _parking(i, blocked=True)
        assert replace(obs, tracks=obs.tracks[:1]) == _parking(i)
        tick = blocked.tick(obs)
        assert tick.progress_state == "HOLD"
        assert tick.u_issued.throttle == 0. and tick.u_issued.brake > 0.
    changing = VisibleShield()
    for i in range(3):
        tick = changing.tick(_parking(i))
    assert tick.shield_status == "VERIFIED_PULSE"
    abort = changing.tick(_parking(3, blocked=True))
    assert abort.u_issued.brake == 1. and abort.u_issued.throttle == 0.
    assert abort.progress_state == "REASSESS"


def test_g1_straight_stationary_lead_is_not_an_exit():
    shield = VisibleShield()
    assert VisibleShield().tick(_frame(0)).shield_status == "BASE_PASS"
    for i in range(12):
        t = shield.tick(_frame(i, (_vehicle("lead", 4.8 + 2.),)))
        assert t.progress_state == "HOLD"
        assert t.u_issued.throttle == 0. and t.u_issued.brake > 0.
        assert "a_base" in t.first_rejection_reason_by_candidate
        assert t.first_rejection_reason_by_candidate["a_creep"] == "terminal/no_clearer_exit"


@pytest.mark.parametrize("stop", [{"red_light_stop_dist_m": 1.5}, {"stop_sign_dist_m": 2.5}])
@pytest.mark.parametrize("command", [(.5, 0., -.65), (0., .4, 0.)])
def test_g1_legal_stop_and_native_hold(stop, command):
    shield = VisibleShield()
    baseline = VisibleShield().tick(_frame(0, command=command))
    assert baseline.u_issued.as_tuple() == command
    for i in range(6):
        t = shield.tick(_frame(i, command=command, **stop))
        assert t.progress_state == "HOLD"
        assert t.u_issued.throttle == 0. and t.u_issued.brake > 0.
        if command[0] == 0.:
            assert t.shield_status == "BASE_HOLD" and not t.overlay_override
        else:
            assert t.first_rejection_reason_by_candidate["a_base"] == "terminal/legal_stop"


def test_g1_no_elapsed_override_or_reused_capture_release():
    shield = VisibleShield()
    for i in range(12):
        obs = replace(_parking(i), measurement_age_s=.16, decision_ns=(i+1)*10**9)
        assert shield.tick(obs).progress_state == "HOLD"
    for i in range(12, 16):
        obs = replace(_parking(i), decision_ns=(i+1)*10**9, capture_frame=12)
        assert shield.tick(obs).progress_state == "HOLD"
    for i in range(16, 19):
        t = shield.tick(replace(_parking(i), decision_ns=(i+1)*10**9))
        assert t.progress_state == ("HOLD" if i < 18 else "VERIFIED_PULSE")


def test_g1_parallel_and_oncoming_traffic_need_evidence_for_a_cut_in():
    parallel = _vehicle("parallel", 4.8, 3.5, vx=6.)
    oncoming = replace(_vehicle("oncoming", 12., -3.5, vx=-8.), yaw_rad=math.pi)
    obs = _frame(0, (parallel, oncoming), speed=6.)
    assert VisibleShield().tick(obs).shield_status == "BASE_PASS"

    def motions(track):
        return {m.name: m for m in motion_hypotheses(track, [0., 1., 3.])}

    assert set(motions(parallel)) == {"constant_velocity", "braking_lead"}
    assert set(motions(oncoming)) == {"constant_velocity"}
    assert "lateral_cut_in" in motions(replace(parallel, yaw_rad=-.2))
    assert "lateral_cut_in" not in motions(replace(parallel, center_xy=(-4., 3.5), yaw_rad=-.2))
    merging = replace(parallel, center_xy=(4.8, 2.4), velocity_xy=(6., -.8), width_m=1.8)
    np.testing.assert_allclose(motions(merging)["lateral_cut_in"].y, (2.4, 1.25, 0.))
    # With at most one pending tick the coast fallback clears the cut-in.
    tick = VisibleShield().tick(replace(obs, tracks=(merging,), native_command=(1., 0., 0.)))
    assert tick.first_rejection_reason_by_candidate["a_base"] == "visible/parallel/lateral_cut_in"
    assert tick.shield_status == "SHIELD_MODULATED" and tick.u_issued.throttle == 0.
    assert tick.min_visible_clearance_m > 0.


def test_g1_vad_lidar_translation_changes_stopping_clearance():
    # The weak-plant rollout needs about 10.58 m between centres for this truck.
    boxes = [[0., 10.85, 0., 2., 7., 2., -math.pi, 0., 0.]]
    unshifted, _ = vad_detections_to_tracks_v6(boxes, [.98], [1], lidar_to_ego_x_m=0.)
    tracks, _ = vad_detections_to_tracks_v6(boxes, [.98], [1])
    assert tracks[0].center_xy == pytest.approx((10.46, 0.))
    assert VisibleShield().tick(_frame(0, unshifted, speed=5.)).shield_status == "BASE_PASS"
    tick = VisibleShield().tick(_frame(0, tracks, speed=5.))
    assert tick.first_rejection_reason_by_candidate["a_base"] == "visible/0/stationary"
    assert tick.shield_status == "SHIELD_MODULATED" and tick.min_visible_clearance_m > 0.


def test_g1_moving_van_is_both_occluder_and_braking_threat():
    boxes = [[0., 4.8 + 13.8 + .39, 0., 2., 4.8, 2., -math.pi, 0., 8.]]
    (van,), _ = vad_detections_to_tracks_v6(boxes, [.98], [1])
    assert van.occluder_capable and van.velocity_xy == (8., 0.)
    hypotheses = motion_hypotheses(van, [0., 1., 2.])
    assert "braking_lead" in {m.name for m in hypotheses}
    assert all(m.name != "stationary" for m in hypotheses)
    obs = _frame(0, (van,), speed=12.)
    clear = VisibleShield().tick(replace(obs, tracks=()))
    t = VisibleShield().tick(obs)
    assert clear.shield_status == "BASE_PASS"
    assert t.first_rejection_reason_by_candidate["a_base"].endswith("/braking_lead")
    assert t.u_issued.brake > 0 and t.min_visible_clearance_m > 0.


def test_g1_commanded_tail_scales_only_partial_strong_braking():
    ego = EgoStateV6(speed_mps=14.5)
    commands = [(0., pedal, 0.) for pedal in (.25, 1., .05, 0.)]
    plant = BrakingPlantEnvelope()
    full = rollout_bank(ego, (), commands, plant, delay_ticks=0)
    rear = rollout_bank(ego, (), commands, plant, delay_ticks=0, strong_tail_commanded=True)
    np.testing.assert_array_equal(rear.t, full.t)
    np.testing.assert_array_equal(rear.speed[0], full.speed[0])
    np.testing.assert_array_equal(rear.speed[1, 1:], full.speed[1, 1:])
    np.testing.assert_array_equal(rear.speed[1, 0, :5], full.speed[1, 0, :5])
    assert rear.accel[1, 0, 4] == pytest.approx(-.25 * 7.5)
    switch = np.flatnonzero(rear.speed[1, 0] <= 6.)[0]
    assert rear.accel[1, 0, switch] == pytest.approx(-.25 * 27.)


def test_g1_partial_brake_clears_aligned_follower_without_extending_front_stop():
    rear = _vehicle("follower", -25., vx=14.5)
    # The weak stop fits inside 28 m. Sustaining the partial pedal for the
    # front check would overshoot the line, while coasting really does.
    obs = _frame(0, (rear,), speed=14.5, command=(0., .25, 0.),
                 speed_limit_mps=20., red_light_stop_dist_m=28.)
    tick = VisibleShield().tick(obs)
    why = tick.first_rejection_reason_by_candidate
    assert why["a_stop"] == "rear/follower/rear_follower"
    assert why["a_coast"] == "terminal/red_light"
    assert "a_soft" not in why
    assert tick.shield_status == "BASE_PASS" and tick.min_rear_clearance_m > 0.


@pytest.mark.parametrize("rear_x, action, pedal", [
    (-24.2, "a_medium", .5), (-22., "a_soft", .25),
])
def test_g1_rear_follower_rules_out_hard_braking_but_allows_soft(rear_x, action, pedal):
    # At 24.2 m sustained medium braking also clears the follower.
    lead = _vehicle("lead", 14.25)
    rear = _vehicle("follower", rear_x, vx=10.)
    obs = _frame(0, (lead, rear), speed=8., command=(0., 1., 0.))
    distant = replace(rear, center_xy=(-26.9, 0.))
    assert VisibleShield().tick(replace(obs, tracks=(lead, distant))).shield_status == "BASE_PASS"
    t = VisibleShield().tick(obs)
    assert t.shield_status == "SHIELD_MODULATED" and t.selected_action_id == action
    assert t.u_issued == ControlCommand(0., pedal, 0.)
    assert min(t.min_visible_clearance_m, t.min_rear_clearance_m) > 0.
    why = t.first_rejection_reason_by_candidate
    assert "a_soft" not in why
    assert why["a_stop"] == why["a_base"] == "rear/follower/rear_follower"
    assert why["a_coast"] == "visible/lead/stationary"


def test_g1_one_tick_dropout_keeps_hold_without_chatter():
    shield = VisibleShield()
    occluder = _vehicle("van", 6.6, occluder=True)
    receipts = [shield.tick(_frame(i, tracks)) for i, tracks in
                enumerate(((occluder,), (), (occluder,)))]
    assert all(t.progress_state == "HOLD" for t in receipts)
    assert len({t.u_issued for t in receipts}) == 1
    assert all(t.u_issued.brake > 0 and t.u_issued.throttle == 0 for t in receipts)
    assert receipts[1].min_visible_clearance_m == pytest.approx(1.75)
    # Memory is one observation deep. Disappearance is never a positive
    # launch decision by itself.
    assert shield.tick(_frame(3)).progress_state == "HOLD"
    absent = shield.tick(_frame(4))
    assert absent.min_visible_clearance_m > 100. and absent.u_issued.throttle == 0.


def test_g1_no_escape_reports_each_rejection_and_mitigates():
    barrier = _vehicle("barrier", 4.8 + 7.5)
    obs = _frame(0, (barrier,), speed=10.)
    assert VisibleShield().tick(replace(obs, tracks=())).shield_status == "BASE_PASS"
    t = VisibleShield().tick(obs)
    assert t.shield_status == "NO_JOINT_FEASIBLE_ACTION"
    assert t.u_verified == t.u_issued == t.u_feedback == ControlCommand(0., 1., 0.)
    assert t.min_visible_clearance_m < 0 and t.overlay_override
    why = t.first_rejection_reason_by_candidate
    assert set(why) == {"a_base", "a_coast", "a_soft", "a_medium", "a_firm", "a_stop"}
    assert set(why.values()) == {"visible/barrier/stationary"}


def test_g1_red_light_mitigation_does_not_reward_excess_rear_clearance():
    obs = _frame(0, (_vehicle("follower", -28.8, vx=15.),), speed=17.5,
                 speed_limit_mps=21., red_light_stop_dist_m=4., geometry_source="map")
    # Both maneuvers avoid the follower. Coasting leaves more room behind.
    commands = (ControlCommand(0., 0., 0.), ControlCommand(0., 1., 0.))
    bank = rollout_bank(obs.ego, (), commands, BrakingPlantEnvelope(), delay_ticks=0,
                        rear_horizon_s=4.3)
    sweep = verify_rollouts(bank, obs.ego, obs.tracks)
    np.testing.assert_allclose(sweep.rear, (4.21, .71), atol=.005)
    tick = VisibleShield().tick(obs)
    assert tick.shield_status == "NO_JOINT_FEASIBLE_ACTION"
    assert set(tick.first_rejection_reason_by_candidate.values()) == {"terminal/red_light"}
    assert tick.selected_action_id == "a_stop" and tick.u_issued == commands[1]


@pytest.mark.parametrize("mode", ("emg", "full"))
@pytest.mark.parametrize("sign", (-1, 1))
def test_turn21_adjacent_moving_vehicle_vetoes_native_sweep(mode, sign):
    actor = _vehicle("adjacent", -.5, sign*2.7, vx=4.)
    base = (.5, 0., sign*.4)
    obs = replace(_frame(0, (actor,), command=base, speed=4., geometry_source="map"),
                  applied_command_history=((0., 0., 0.),)*7)
    # Reproduce the raw 1.15 s OBB witness from the original six-tick model.
    bank = rollout_bank(obs.ego, obs.applied_command_history, (base, (0., 1., sign*.4)),
                        BrakingPlantEnvelope(), delay_ticks=6)
    k = round(1.15 / bank.h)
    other = replace(actor, center_xy=(-.5 + 4.*bank.t[k], sign*2.7))
    gaps = [obb_signed_distance((bank.x[0, j, k], bank.y[0, j, k], bank.yaw[0, j, k],
                                 obs.ego.length_m, obs.ego.width_m), other) for j in (0, 1)]
    assert gaps[0] < -.10 and gaps[1] > 0.
    tick = V6Controller(mode).step(obs)
    assert tick.first_rejection_reason_by_candidate["a_base"].startswith("visible/adjacent/")
    assert tick.u_issued.as_tuple() != base


@pytest.mark.parametrize("mode", ("emg", "full"))
def test_shallow_turn_into_adjacent_passing_vehicle_vetoes_base(mode):
    actor = _vehicle("passing", -6., 2.4, vx=11.)
    obs = _frame(0, (actor,), speed=4.5, command=(1., 0., .133754))
    # Both weak-plant delays penetrate the passing vehicle at t = 1.30 s.
    other = replace(actor, center_xy=(-6. + 11.*1.30, 2.4))
    for delay in (0, 1):
        bank = rollout_bank(obs.ego, (), (obs.native_command,), BrakingPlantEnvelope(),
                            delay_ticks=delay)
        k = round(1.30 / bank.h)
        box = OBB((bank.x[0, 0, k], bank.y[0, 0, k]), bank.yaw[0, 0, k],
                  obs.ego.length_m, obs.ego.width_m)
        assert obb_signed_distance(box, other) < -.13
    tick = V6Controller(mode).step(obs)
    assert tick.first_rejection_reason_by_candidate["a_base"].startswith("visible/passing/")
    assert tick.shield_status != "BASE_PASS" and tick.u_issued.as_tuple() != obs.native_command


def test_same_lane_rear_exemption_checks_corner_displacement():
    # At the steering tolerance, the centre shifts just 9.5 cm but the
    # outermost corner moves 21.1 cm over the weak-plant stop.
    actor = _vehicle("follower", -6., vx=11.)
    obs = _frame(0, (actor,), speed=4.5, command=(1., 0., .05))
    tick = VisibleShield().tick(obs)
    assert tick.first_rejection_reason_by_candidate["a_base"] == "rear/follower/rear_follower"
    assert tick.shield_status != "BASE_PASS"


@pytest.mark.parametrize("mode", ("emg", "full"))
@pytest.mark.parametrize("sign", (-1, 1))
@pytest.mark.parametrize("vx", (0., .25, .35, .4))
def test_turn21_mirrored_parked_and_moving_corner(mode, sign, vx):
    actor = _vehicle("corner", -2.4, -sign*2.24, vx=vx)
    base = (.8, 0., sign*.8)
    obs = _frame(0, (actor,), command=base, speed=.75, steer_actual=base[2])
    tick = V6Controller(mode).step(obs)
    assert tick.first_rejection_reason_by_candidate["a_base"].startswith("visible/corner/")
    assert tick.u_issued.as_tuple() != base and tick.min_visible_clearance_m > 0.


@pytest.mark.parametrize("sign", (-1, 1))
def test_turn21_yawed_cyclist_alongside_is_a_visible_conflict(sign):
    cyclist = TrackV6(track_id="bike", center_xy=(-.5, sign*2.), velocity_xy=(4., 0.),
                      classification="cyclist", length_m=1.8, width_m=.8, yaw_rad=sign*.2)
    obs = _frame(0, (cyclist,), speed=4., command=(.5, 0., sign*.4))
    tick = V6Controller("full").step(obs)
    assert tick.first_rejection_reason_by_candidate["a_base"].startswith("visible/bike/")
    assert tick.u_issued.as_tuple() != obs.native_command


def test_turn21_wholly_aft_accounts_for_rotated_extent_age_and_ego_length():
    def follows(track, **kwargs):
        return motion_hypotheses(track, (0., 1.), **kwargs)[0].name == "rear_follower"

    actor = _vehicle("rear", -4.9, vx=1.)
    assert follows(actor)
    assert not follows(replace(actor, yaw_rad=.35))
    assert not follows(replace(actor, pos_sigma_m=.11))
    assert not follows(replace(actor, observation_age_s=.11))
    assert not follows(actor, measurement_age_s=.11)
    assert follows(replace(actor, observation_age_s=.07), measurement_age_s=.07)
    assert not follows(actor, ego=EgoStateV6(length_m=5.1))
    adjacent = replace(actor, center_xy=(-4.9, 2.0))
    assert not follows(adjacent)
    assert follows(adjacent, ego=EgoStateV6(width_m=2.2))


@pytest.mark.parametrize("sign", (-1, 1))
@pytest.mark.parametrize("x, vx, speed, steer, actual", (
    (-6., 5., 4., .25, 0.),  # commanded turn
    (-6., 5., 4., 0., .5),   # wheels still turning
    (-8., 6., 6., .1, 0.),   # small steering input sweeps more than 35 cm
))
def test_turn21_initially_aft_follower_vetoes_encroaching_candidate(sign, x, vx, speed, steer, actual):
    actor = _vehicle("follower", x, sign*1.95, vx=vx)
    straight = _frame(0, (actor,), speed=speed)
    assert VisibleShield().tick(straight).shield_status == "BASE_PASS"
    obs = _frame(0, (actor,), speed=speed, command=(.5, 0., sign*steer), steer_actual=sign*actual)
    tick = VisibleShield().tick(obs)
    assert tick.first_rejection_reason_by_candidate["a_base"] == "rear/follower/rear_follower"
    assert tick.u_issued.as_tuple() != obs.native_command


@pytest.mark.parametrize("mode", ("emg", "full"))
def test_turn21_straight_tailgater_launch_released(mode):
    obs = _frame(0, (_vehicle("tail", -4.95, vx=.5),), command=(.8, 0., 0.))
    tick = V6Controller(mode).step(obs)
    assert tick.min_rear_clearance_m < 0. and tick.shield_status == "BASE_PASS"
    assert tick.u_issued.as_tuple() == obs.native_command


@pytest.mark.parametrize("vx", (.25, .30, .35))
def test_turn21_straight_follower_speed_boundary(vx):
    obs = _frame(0, (_vehicle("tail", -4.95, vx=vx),), command=(.8, 0., 0.))
    tick = VisibleShield().tick(obs)
    if vx > .30:
        assert tick.shield_status == "BASE_PASS" and tick.min_rear_clearance_m < 0.
    else:
        assert tick.first_rejection_reason_by_candidate["a_base"].startswith("visible/tail/")
