"""G2 observable-prefix twins, decision traces and offline Bench2Drive replays."""
import ast
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from hegel_contingency.v6 import (
    OCCLUDED_WITH_SUPPORT, OPPORTUNITY_STAGES, PREPARATION_STAGES, UNKNOWN_GEOMETRY, VISIBLE,
    BrakingPlantEnvelope, ContingencyReceipt, EgoStateV6, InformationTimingModel,
    MapPolylineV6, ObservationV6, OcclusionLocus, TrackV6, V6Controller, V6TickReceipt,
    VisibilitySpeedEnvelope, build_contingency_candidates, classify_support, conflict_time_intervals,
    evaluate_preparation, extract_occlusion_loci, hidden_time_intervals, information_features,
    motion_hypotheses, observation_digest, resolution_weights, robust_cvar_loss,
    signed_conflict_gaps, signed_time_separation,
)
from hegel_contingency.v6.contingency_bank import direct_action
from hegel_contingency.v6.occlusion_loci import (
    EMERGENCE_GRID_S, physical_emergence_bank, signed_physical_gaps,
)
from hegel_contingency.v6.preparation_value import _common_loss, _continuations, _prefix


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts/hegel_contingency"
with patch.object(sys, "path", sys.path.copy()):
    sys.path[:0] = [str(SCRIPTS), str(Path(__file__).parent)]
    import b2d_state_agent as state_v5
    import b2d_vad_agent as vad_v5
    import b2d_v6_state_agent as state
    import b2d_v6_vad_agent as vad
    if sys.version_info >= (3, 10):
        import b2d_external_eval_v2 as evaluator
        from test_b2d_external_eval import driver  # existing raycast world fixture
    else:
        evaluator = None

        @pytest.fixture
        def driver():
            pytest.skip("test_b2d_external_eval driver fixture requires Python >= 3.10")


def _vehicle(name, x, y=0., vx=0., vy=0., *, large=False, length=4.8):
    return TrackV6(track_id=name, center_xy=(x, y), velocity_xy=(vx, vy),
                   classification="vehicle", occluder_capable=large, length_m=length)


def _van(x=8.5, y=3.):
    return _vehicle("van", x, y, large=True, length=5.)


def _obs(i=0, tracks=(), v=8., command=(0., 0., 0.), **kwargs):
    return ObservationV6(capture_frame=i, decision_frame=i, decision_ns=i*50000000,
                         ego=EgoStateV6(speed_mps=v), tracks=tracks, native_command=command, **kwargs)


def _check(obs, receipt):
    assert isinstance(receipt, V6TickReceipt)
    assert receipt.u_verified == receipt.u_issued == receipt.u_feedback
    assert receipt.u_base.as_tuple() == obs.native_command
    assert receipt.overlay_override == (receipt.u_issued != receipt.u_base)
    assert receipt.observation_digest == observation_digest(obs)
    chain = receipt.opportunity_chain
    assert all(type(chain[k]) is bool for k in OPPORTUNITY_STAGES + PREPARATION_STAGES)
    assert chain["applied_control_changed"] == receipt.overlay_override
    assert chain["first_rejection_stage"] == next((k for k in PREPARATION_STAGES if not chain[k]), None)
    assert math.isfinite(chain["vop_t"]) and 0. <= chain["delta_a_max"] <= 1.+1e-10
    assert type(chain["active_loci_count"]) is int
    assert ContingencyReceipt.from_dict(json.loads(json.dumps(receipt.to_dict()))).digest == receipt.digest
    assert chain["selected"] == chain["issued"] == chain["feedback"]
    assert chain["selected"] == (receipt.selected_action_id in receipt.candidate_contract_ids)
    if chain["selected"]:
        assert chain["verified"] and chain["proposed"] and chain["native_command_changed"]
        assert receipt.min_visible_clearance_m > 0 and receipt.min_rear_clearance_m > 0
        assert receipt.overlay_override and chain["first_rejection_stage"] is None


def test_g2_shadow_tangent_support_curve_and_censoring():
    van = _van()
    obs = _obs(tracks=(van,))
    locus, = extract_occlusion_loci(obs)
    assert locus.occluder_track_id == "van" and locus.lateral_side == 1
    assert locus.edge_xy == (11., 2.) and locus.path_arc_s_m == pytest.approx(13.5)
    assert locus.angular_width_rad == pytest.approx(math.atan2(4., 6.)-math.atan2(2., 11.))
    assert locus.edge_angular_rate_radps == pytest.approx(16./125.)
    assert locus.hazard_class == "pedestrian" and locus.support_status == OCCLUDED_WITH_SUPPORT
    assert classify_support(obs, van, (13.5, 1.), locus.conflict_xy) == VISIBLE
    assert extract_occlusion_loci(_obs(tracks=(_van(-8.),))) == ()
    other, = extract_occlusion_loci(_obs(tracks=(_van(y=-3.),)))
    assert other.lateral_side == -1 and other.edge_xy == (11., -2.)
    turned, = extract_occlusion_loci(_obs(tracks=(replace(van, yaw_rad=.1),),
                                          route_waypoints_local=((6., 0.), (18., 2.))))
    assert turned.conflict_xy[1] > 0 and turned.path_arc_s_m > turned.conflict_xy[0]
    assert turned.angular_width_rad != locus.angular_width_rad

    unknown = replace(obs, ego=replace(obs.ego, geometry_valid=False))
    for bad in (unknown, _obs(tracks=(replace(van, confidence=.2),)),
                replace(obs, measurement_age_s=.6)):
        unsupported, = extract_occlusion_loci(bad)
        assert unsupported.support_status == UNKNOWN_GEOMETRY
        assert VisibilitySpeedEnvelope().build(bad, (unsupported,)) is None
        assert not build_contingency_candidates(bad, (unsupported,))
        chain = V6Controller("full").step(bad).opportunity_chain
        assert chain["occlusion_locus_detected"] and not chain["proposed"]
        assert chain["first_rejection_stage"] == "perception_supported"
    crossing = MapPolylineV6(((13.5, -4.), (13.5, 4.)), "ped_crossing")
    supported, = extract_occlusion_loci(replace(unknown, map_polylines=(crossing,)))
    assert supported.support_status == OCCLUDED_WITH_SUPPORT
    divider = MapPolylineV6(((0., 1.75), (30., 1.75)), "divider")
    assert "cyclist" in {l.hazard_class for l in extract_occlusion_loci(
        replace(unknown, map_polylines=(divider,)))}


def test_g2_exact_interval_unions_and_grazing():
    locus, = extract_occlusion_loci(_obs(tracks=(_van(),)))
    # Both visits are wholly between samples. The gap must remain usable.
    poses = np.array([(0., 0., 0., 0.), (3., 30., 0., 0.), (6., 0., 0., 0.)])
    windows = conflict_time_intervals(poses, locus)
    np.testing.assert_allclose(windows, ((1.035, 1.665), (4.335, 4.965)))
    hidden = hidden_time_intervals(locus, .5, emergence_intervals=((0., .1), (1.5, 1.5), (3.8, 3.8)))
    assert len(hidden) == 2 and signed_time_separation(windows, hidden[:1]) > 0.
    assert signed_time_separation(windows, hidden) < 0.
    assert signed_time_separation(windows, ()) == math.inf
    assert signed_time_separation(((1., 2.),), ((2., 3.),)) == 0.
    batch = signed_conflict_gaps(poses[:, 0], poses[None, :, 1], poses[None, :, 2],
                                 poses[None, :, 3], locus, np.array([3.8]))
    assert batch[0] == pytest.approx(signed_time_separation(windows, hidden[1:]))
    tangent = poses.copy()
    tangent[:, 2] = 1.+locus.conflict_radius_m
    np.testing.assert_allclose(conflict_time_intervals(tangent, locus), ((1.11, 1.59), (4.41, 4.89)))
    # A turning OBB sweeps over the point at mid-turn with both ends clear.
    spin = ((0., 11., 0., -math.pi/3), (1., 11., 0., math.pi/3))
    (start, end), = conflict_time_intervals(spin, locus)
    assert 0. < start < .5 < end < 1.


def test_g2_geometric_clock_confirmation_and_right_censored_dev_fit():
    obs = _obs(tracks=(_van(),))
    locus, = extract_occlusion_loci(obs)
    t = np.linspace(0., 3., 61)
    poses = np.column_stack((t, t*8, t*0, t*0))
    geom = InformationTimingModel()
    seen = geom.estimate(obs, locus, poses)
    assert .1 < seen < 1.5
    eye = 8.*(seen-.1)
    dx, dy = locus.emergence_xy
    assert ((dx-eye)*2. - dy*(11.-eye))/math.hypot(dx-eye, dy) == pytest.approx(.5, abs=.002)
    assert geom.estimate(replace(obs, measurement_age_s=.12), locus, poses) == pytest.approx(seen+.12)
    assert math.isinf(geom.estimate(obs, locus, poses[:6]))
    z = information_features(obs, locus)
    model = InformationTimingModel("survival")
    assert len(z) == 6 and model.estimate(obs, locus, poses) == pytest.approx(seen+.10)
    # Two resolutions in four seconds of exposure, including a censored row.
    model.fit_dev([z, z, z], [1., 1., 2.], [1, 1, 0])
    assert model.survival(2., z) == pytest.approx(math.exp(-1.))
    fitted = model.estimate(obs, locus, poses)
    assert fitted == pytest.approx(seen+2.*math.log(2.))
    with pytest.raises(ValueError):
        model.fit_dev([z], [2.], [0])
    x = np.arange(4., 13.)[:, None]*t
    clocks = InformationTimingModel("survival").estimate_bank(obs, locus, t, x, 0.*x)
    shuffled = InformationTimingModel("shuffled", seed=9)
    permuted = shuffled.estimate_bank(obs, locus, t, x, 0.*x)
    np.testing.assert_array_equal(np.sort(clocks), np.sort(permuted))
    np.testing.assert_array_equal(permuted, shuffled.estimate_bank(obs, locus, t, x, 0.*x))
    assert not np.array_equal(permuted, clocks)
    assert InformationTimingModel("fixed_delay", fixed_delay_s=.3).estimate(
        obs, locus, poses) == pytest.approx(.4)


def test_g2_bank_arc_cap_resolution_weights_and_robust_tail():
    obs = _obs(tracks=(_van(),))
    loci = extract_occlusion_loci(obs)
    bank = build_contingency_candidates(obs, loci)
    assert {c.delta_v for c in bank} >= {1.5, 2.5, 4.5, 6., 8.}
    assert any(c.contract_id == "stop_before" for c in bank)
    assert {c.lateral for c in bank} == {0., -.35}
    tight = replace(obs, ego=replace(obs.ego, left_boundary_m=-1.59))
    assert not any(c.lateral for c in build_contingency_candidates(tight, loci))
    duplicate = bank + (replace(bank[0], contract_id="copy"),)
    assert resolution_weights(bank).sum() == pytest.approx(1.)
    assert resolution_weights(duplicate).sum() == pytest.approx(1.)
    assert evaluate_preparation(obs, loci, duplicate).delta_a == pytest.approx(
        evaluate_preparation(obs, loci, bank).delta_a)
    assert robust_cvar_loss(2., 12., (.02, .05)) == pytest.approx(2.5+.25*7.)
    assert robust_cvar_loss(12., 2., (.2, .6)) == pytest.approx(10.+.25*12.)
    env = VisibilitySpeedEnvelope(BrakingPlantEnvelope(), tau_react=.3, d_reserve=4.)
    cap = env.speed_cap(obs, loci)
    assert .3*cap + cap**2/8.4 == pytest.approx(9.5)
    assert env.build(obs, loci).speed_cap_mps == cap
    assert env.build(replace(obs, ego=EgoStateV6(speed_mps=5.)), loci) is None
    arc = np.arange(1, 7)*math.pi/12
    path = 16.*np.column_stack((np.sin(arc), 1.-np.cos(arc)))
    bounded = env.build(replace(obs, native_trajectory_xy=path), loci).retime(path)
    assert np.max(np.linalg.norm(np.diff(bounded, axis=0, prepend=[[0., 0.]]), axis=1)) <= cap*.5+1e-10
    assert bounded[-1, 1] > 0. and bounded[-1, 1] < path[-1, 1]


@pytest.mark.parametrize("velocity", [
    (1.5000005, 0., 0.), (2.5, 0., .002), (4.5000008, 0., 0.),
])
def test_g2_saturated_yield_ids_are_unique_at_grid_speeds(velocity):
    ego = SimpleNamespace(get_velocity=lambda: SimpleNamespace(
        x=velocity[0], y=velocity[1], z=velocity[2]))
    obs = _obs(tracks=(_van(18.),), v=state.fixtures.speed(ego))
    locus, = extract_occlusion_loci(obs)
    assert locus.support_status == OCCLUDED_WITH_SUPPORT
    bank = build_contingency_candidates(obs, (locus,))
    assert len({c.contract_id for c in bank}) == len(bank)
    assert [c.delta_v for c in bank if not c.lateral] == [
        dv for dv in (1.5, 2.5, 4.5) if dv <= obs.ego.speed_mps]
    assert resolution_weights(bank).sum() == pytest.approx(1.)
    receipt = V6Controller(mode="full").step(obs)
    assert receipt.opportunity_chain["active_loci_count"] == 1
    _check(obs, receipt)


def _walk_replay(mode, emerges):
    """20 Hz closed loop with immediate CARLA 0.9.15 pedal transport."""
    controller = V6Controller(mode)
    trace, positions = [], []
    history = ()
    x, v, impact = 0., 8., 0.
    for i in range(130):
        tracks = (_van(8.5-x),)
        # turn21_carla0915_actuation_chronology.json removed six queued
        # pedals. Reveal six frames later to keep the same emergency stop point.
        if emerges and i >= 10:
            y = 2.25-1.5*(i-10)*.05
            tracks += (TrackV6(track_id="ped", center_xy=(13.5-x, y), velocity_xy=(0., -1.5),
                               length_m=.6, width_m=.6, classification="pedestrian"),)
            if abs(13.5-x) <= 2.7 and abs(y) <= 1.3:
                impact = v
                break
        obs = _obs(i, tracks, v, (min(.65, max(0., 8.-v)), 0., 0.),
                   applied_command_history=history)
        # No clearance for a lateral maneuver in this single-lane replay.
        obs = replace(obs, ego=replace(obs.ego, lane_width_m=3.1,
                                       left_boundary_m=-1.55, right_boundary_m=1.55))
        receipt = controller.step(obs)
        _check(obs, receipt)
        trace.append(receipt)
        positions.append((x, v))
        history = (receipt.u_issued.as_tuple(),)
        throttle, brake, steer = history[-1]
        assert steer == 0.
        speed = max(0., v + .05*(3.*throttle-4.2*brake))
        x += .025*(v+speed)
        v = speed
    return trace, np.array(positions), impact


@pytest.mark.parametrize("mode", ["geom", "full"])
def test_g2_pedestrian_twin_intervention_impact_cost_and_recovery(mode):
    hazard, _, impact = _walk_replay(mode, True)
    empty, poses, _ = _walk_replay(mode, False)
    emergency, _, emergency_impact = _walk_replay("emg", True)
    assert [t.digest for t in hazard[:10]] == [t.digest for t in empty[:10]]
    assert hazard[10].observation_digest != empty[10].observation_digest
    assert all(not r.overlay_override for r in emergency[:10])
    early = next(r.opportunity_chain for r in hazard[:10] if r.opportunity_chain["selected"])
    assert early["selected"] and early["delta_a_max"] > .05 and early["vop_t"] > .05
    assert impact < emergency_impact and emergency_impact > 0.
    assert poses[-1, 1] > 6. and poses[:, 1].mean() > 4.
    assert poses[-1, 0] > 30. and not empty[-1].overlay_override


def _twins(prefix, left, right, mode="geom"):
    def run(last):
        ctrl = V6Controller(mode)
        trace = []
        for obs in prefix + (last,):
            receipt = ctrl.step(obs)
            _check(obs, receipt)
            trace.append(receipt)
        return trace
    a, b = run(left), run(right)
    assert [t.digest for t in a[:-1]] == [t.digest for t in b[:-1]]
    assert a[-1].observation_digest != b[-1].observation_digest
    return a, b


def test_g2_moving_truck_is_both_obstacle_and_occluder():
    # Move the lead in by 12 m/s * .25 s of removed pending travel.
    truck = _vehicle("truck", 18.6, vx=8., large=True)
    prefix = (_obs(0, (truck,), 12., (.5, 0., 0.)),)
    crossing = _vehicle("crossing", 25., -3., vy=7.)
    seen, empty = _twins(prefix, _obs(1, (truck, crossing), 12.), _obs(1, (truck,), 12.))
    locus, = extract_occlusion_loci(prefix[0])
    assert locus.occluder_moving and locus.hazard_class == "crossing_vehicle"
    assert locus.occluder_speed_mps == 8. and locus.support_status == OCCLUDED_WITH_SUPPORT
    assert seen[0].opportunity_chain["active_loci_count"] == 1
    assert "braking_lead" in {m.name for m in motion_hypotheses(truck, [0., 1.])}
    assert empty[0].first_rejection_reason_by_candidate["a_base"].endswith("/braking_lead")
    assert empty[0].u_issued.brake > 0.


def test_g2_cut_in_intent_has_no_extra_visible_track():
    adjacent = _vehicle("adjacent", 9.5, 2.6, 4., -.2)
    prefix = (_obs(0, (adjacent,), command=(.5, 0., 0.)),)
    lane = replace(adjacent, velocity_xy=(4., 0.))
    merge = replace(adjacent, center_xy=(9.7, 2.5), velocity_xy=(4., -1.5))
    seen, _ = _twins(prefix, _obs(1, (merge,)), _obs(1, (lane,)))
    intent, = extract_occlusion_loci(prefix[0])
    assert intent.hazard_class == "cut_in_vehicle" and intent.emergence_xy == adjacent.center_xy
    assert intent.occluder_track_id == adjacent.track_id
    assert prefix[0].tracks == (adjacent,)
    assert seen[0].opportunity_chain["selected"] and 0. < seen[0].u_issued.brake < 1.
    assert all("phantom" not in s for s in seen[0].first_rejection_reason_by_candidate.values())
    parallel = replace(lane, velocity_xy=(8., 0.))
    assert not extract_occlusion_loci(_obs(tracks=(parallel,)))
    blocked = _vehicle("slow", 18., 2.6, 2.)
    assert any(l.hazard_class == "cut_in_vehicle"
               for l in extract_occlusion_loci(_obs(tracks=(parallel, blocked))))


def test_g2_nonmonotone_arrival_pass_and_stop_both_beat_gentle():
    van = _van(y=4.5)
    obs = _obs(tracks=(van,))
    locus, = extract_occlusion_loci(obs)
    t = np.arange(81)*.05
    def gap(b, duration):
        braking = np.minimum(duration, np.maximum(0., t-.05))
        x = 8.*t - b*braking*(np.maximum(0., t-.05)-.5*braking)
        poses = np.column_stack((t, x, 0.*t, 0.*t))
        reveal = InformationTimingModel().estimate(obs, locus, poses)
        return signed_time_separation(conflict_time_intervals(poses, locus),
                                      hidden_time_intervals(locus, reveal))
    assert gap(0., 0.) > 0. and gap(4.2, 8./4.2) > 0.
    assert gap(2.5/1.5, 1.) < 0.
    person = TrackV6(center_xy=(13.5, 4.), velocity_xy=(0., -2.5), classification="pedestrian",
                     length_m=.6, width_m=.6)
    passed, _ = _twins((obs,), _obs(1, (van, person)), _obs(1, (van,)))
    assert passed[0].selected_action_id == "a_base"
    assert not passed[0].opportunity_chain["preparation_preferred"]


def test_g2_rear_follower_suppresses_hard_preparation():
    rear = _vehicle("rear", -24.2, vx=10.)
    bare = _obs(1, (_van(),), command=(.5, 0., 0.))
    followed = replace(bare, tracks=(_van(), rear))
    alone, joint = _twins((_obs(),), bare, followed)
    assert alone[-1].opportunity_chain["selected"] and alone[-1].u_issued.brake > .5
    assert joint[-1].u_issued.brake < alone[-1].u_issued.brake
    assert joint[-1].first_rejection_reason_by_candidate["a_stop"] == "rear/rear/rear_follower"
    assert min(joint[-1].min_visible_clearance_m, joint[-1].min_rear_clearance_m) > 0.
    assert joint[-1].shield_status != "NO_JOINT_FEASIBLE_ACTION"


def test_g2_mode_differentiation_fifo_and_binding_gate():
    obs = _obs(tracks=(_van(),), command=(.5, 0., 0.))
    modes = ("emg", "viscap", "geom", "full", "full_fixed_delay", "full_shuffled")
    outputs = {}
    for mode in modes:
        ctrl = V6Controller(mode, seed=19)
        receipt = ctrl.step(obs)
        _check(obs, receipt)
        outputs[mode] = receipt
        assert V6Controller(mode, seed=19).step(obs).digest == receipt.digest
        if mode.startswith("full") or mode == "geom":
            value = ctrl.last_value
            assert value.vop_t == pytest.approx(min(value.j_wait)-value.j_prep)
            assert receipt.opportunity_chain["vop_t"] == value.vop_t
    assert not outputs["emg"].overlay_override and not outputs["viscap"].overlay_override
    assert outputs["geom"].overlay_override and outputs["full"].overlay_override
    assert len({outputs[k].opportunity_chain["vop_t"] for k in modes[2:]}) >= 2
    assert V6Controller("viscap").step(_obs(tracks=(_van(7.),))).selected_action_id == "viscap"
    assert not V6Controller("geom", eta_t=100.).step(obs).overlay_override
    fifo = ((0., 1., 0.),)*6
    buffered = V6Controller("geom").step(replace(obs, applied_command_history=fifo))
    assert buffered.opportunity_chain["vop_t"] != outputs["geom"].opportunity_chain["vop_t"]
    assert buffered.opportunity_chain["vop_t"] == V6Controller("geom").step(
        replace(obs, applied_command_history=fifo[-1:])).opportunity_chain["vop_t"]
    plant = BrakingPlantEnvelope()
    contracts = build_contingency_candidates(obs, extract_occlusion_loci(obs), plant)
    commands = tuple(direct_action(obs, c, plant).command for c in contracts)
    speed, _, _, _ = _prefix(obs, fifo, 4.2, contracts, commands)
    # No carry-over brake credit on the unprepared throttle trajectory.
    np.testing.assert_allclose(speed[:, -1, 1], 8. + .05*3.*.5)


@pytest.mark.parametrize("native", [1.5, -4.2])
def test_g2_only_emergency_recourse_coasts_through_brake_onset(native):
    speed = np.full((1, 81), 8.)
    arc = speed * (np.arange(81)*.05)
    # Even a native pedal equal to the emergency brake continues immediately.
    hold, brake = _continuations(speed, arc, np.array([6]), 4.2, native)
    assert hold[0][0, 7] == pytest.approx(8. + .05*native)
    v, d = brake
    np.testing.assert_allclose(v[:, :11], speed[:, :11])
    np.testing.assert_allclose(d[:, :11], arc[:, :11])
    assert v[0, 11] == pytest.approx(8. - .05*4.2)
    assert d[0, -1] == pytest.approx(arc[0, 6] + .20*8. + 8.0**2/(2.*4.2))


@pytest.mark.parametrize("mode", ["full", "full_sep"])
def test_g2_wait_deadline_includes_brake_onset_at_both_endpoints(mode):
    # At 8 m/s the immediate and last-wait stops are 9.62 and 13.62 m.
    # The two conflict entries are at 9.35 and 13.35 m respectively.
    for x, critical in ((7.5, False), (11.5, True)):
        controller = V6Controller(mode)
        controller.step(_obs(tracks=(_van(x),)))
        assert controller.last_value.critical_deadline is critical


def _fixed_clock(reveal):
    return InformationTimingModel("fixed_delay", confirmation_latency_s=0., fixed_delay_s=reveal)


def test_turn21_path_b_reveal_cannot_move_the_physical_crossing():
    locus = OcclusionLocus("ped", None, (15., 2.75), (15., 0.), 15., 1, "pedestrian",
                           OCCLUDED_WITH_SUPPORT, False, 0., .2, 0., 2.5, .75, (.02, .20))
    t = np.arange(81)*.05
    # Reproduce the Path A sign flip on the same 10 m/s ego trajectory.
    gaps = [signed_conflict_gaps(t, 10.*t, 0.*t, 0.*t, locus, reveal) for reveal in (.95, 1.05)]
    np.testing.assert_allclose(gaps, (-.065, .035))
    emergence, enter, leave = physical_emergence_bank(locus)
    np.testing.assert_array_equal(emergence, EMERGENCE_GRID_S)
    np.testing.assert_allclose(enter, emergence+.8)
    np.testing.assert_allclose(leave, emergence+1.4)
    obs = _obs(v=10.)
    contracts = build_contingency_candidates(obs, (locus,))
    for reveal in (.95, 1.05):
        with patch("hegel_contingency.v6.preparation_value.signed_physical_gaps",
                   wraps=signed_physical_gaps) as compare:
            evaluate_preparation(obs, (locus,), contracts, timing_model=_fixed_clock(reveal),
                                 separate_physical_clock=True)
        assert compare.called
        for call in compare.call_args_list:
            start, end = call.args[-2:]
            np.testing.assert_array_equal(start, enter)
            np.testing.assert_array_equal(end, leave)
            fixed = signed_physical_gaps(t, 10.*t, 0.*t, 0.*t, locus, start, end)
            np.testing.assert_allclose(fixed, (-.215, -.565, -.315, .035, .385, .785))


def test_path_b_two_vans_share_one_empty_continuation():
    throttle = (1., 0., 0.)
    obs = _obs(v=8., tracks=(_van(7.5, 3.), replace(_van(11.5, -3.), track_id="far")),
               command=throttle, applied_command_history=(throttle,))
    loci = extract_occlusion_loci(obs)
    assert len(loci) == 2
    contract, = (c for c in build_contingency_candidates(obs, loci) if c.delta_v == 6.)
    with patch("hegel_contingency.v6.preparation_value._common_loss", wraps=_common_loss) as common, \
            patch("hegel_contingency.v6.preparation_value.robust_cvar_loss",
                  wraps=robust_cvar_loss) as objective:
        evaluate_preparation(obs, loci, (contract,), separate_physical_clock=True)
    near, far = objective.call_args_list
    np.testing.assert_array_equal(near.args[0], far.args[0])
    # The empty loss uniquely identifies a native switch row in this fixture.
    # At 2.4 s the near-only switch would already have accelerated to 3.80 m/s.
    hold = common.call_args_list[0].args
    costs, _ = _common_loss(*hold)
    speed, arc = hold[1]
    for call in (near, far):
        row, = np.flatnonzero(costs == call.args[0][0, 0])
        np.testing.assert_allclose((speed[row, 48], arc[row, 48]), (2.15, 9.95625))
    # Positive observations still allow locus-specific recourse.
    assert near.args[1][0, 0] != far.args[1][0, 0]


def test_turn21_path_b_delayed_information_never_lowers_optimal_loss():
    obs = _obs(tracks=(_van(),), command=(.5, 0., 0.))
    loci = extract_occlusion_loci(obs)
    bank = build_contingency_candidates(obs, loci)

    def losses(contracts, reveal):
        value = evaluate_preparation(obs, loci, contracts, timing_model=_fixed_clock(reveal),
                                     separate_physical_clock=True)
        return np.array((value.j_prep,) + value.j_wait)

    # Check both the optimal policy and each root, including a weak yield
    # where the extra delay strictly increases the collision loss.
    for contracts in [bank] + [(c,) for c in bank]:
        early, late = losses(contracts, .95), losses(contracts, 1.05)
        assert np.all(early <= late + 1e-9)
        if contracts == bank[:1]:
            assert early[0] < late[0]
    np.testing.assert_allclose(losses(bank, 4.), losses(bank, 4.1))


def test_turn21_path_b_activates_before_pedestrian_resolution():
    controller = V6Controller("full_sep")
    receipts = []
    for i in range(3):
        # First three observable frames of the G2 pedestrian twins.
        obs = _obs(i, (_van(8.5-.4*i),))
        receipt = controller.step(obs)
        _check(obs, receipt)
        receipts.append(receipt)
    assert any(r.opportunity_chain["selected"] and r.u_issued.brake > 0 for r in receipts)


@pytest.mark.parametrize("mode, clock", [
    ("geom_sep", "geometric"), ("full_sep", "survival"),
    ("full_sep_fixed_delay", "fixed_delay"), ("full_sep_shuffled", "shuffled"),
])
def test_turn21_path_b_supported_by_both_producers(mode, clock):
    ctrl = V6Controller(mode)
    assert ctrl.separate_physical_clock and ctrl.timing_model.mode == clock
    assert "B0_V6_" + mode in state.ARMS and vad._MODES["VAD_V6_" + mode] == mode
    obs = _obs(tracks=(_van(),), command=(.5, 0., 0.))
    _check(obs, ctrl.step(obs))


def test_turn21_execution_row_binds_contract_to_preview_and_feedback():
    obs = _obs(tracks=(_van(),), command=(.5, 0., 0.))
    receipt = V6Controller("full_sep").step(obs)
    row = vad.execution_row(receipt, receipt.u_issued)
    assert row["contract_mapped"] and row["selected_contract_id"] in receipt.candidate_contract_ids
    assert row["u_observed_applied"] is None
    with pytest.raises(ValueError):
        replace(receipt, candidate_contract_ids=())
    for flag in ("selected", "issued", "feedback", "verified", "proposed"):
        with pytest.raises(ValueError):
            replace(receipt, opportunity_chain=dict(receipt.opportunity_chain, **{flag: False}))
    native = V6Controller("emg").step(obs)
    unknown = replace(native, selected_action_id="unknown")
    row = vad.execution_row(unknown, native.u_issued)
    assert row["selected_contract_id"] is None and row["contract_mapped"] is False


@pytest.mark.parametrize("mode", ["geom", "full"])
def test_g2_combined_urban_50_tick_budget(mode):
    ctrl = V6Controller(mode)
    samples = []
    for i in range(55):
        obs = _obs(i, (_van(11.-.08*i), _vehicle("truck", 24.-.02*i, -3.5, 7., large=True),
                       _vehicle("rear", -28.+.05*i, vx=8.), _vehicle("lead", 32., vx=6.6),
                       TrackV6(center_xy=(15.-.05*i, -4.+.025*i), classification="pedestrian",
                               velocity_xy=(0., .5), length_m=.5, width_m=.5),
                       _vehicle("opposite", 60., -17., -7.)), command=(.25, 0., 0.))
        start = perf_counter_ns()
        receipt = ctrl.step(obs)
        elapsed = (perf_counter_ns()-start)*1e-6
        _check(obs, receipt)
        assert receipt.opportunity_chain["active_loci_count"] >= 2
        if i >= 5:
            samples.append(elapsed)
    median, p99 = np.percentile(samples, (50, 99))
    print("V6_%s + shield urban 50 ticks median=%.6f ms p99=%.6f ms" % (mode, median, p99))
    assert p99 <= 15.


_FORBIDDEN = ("bev", "metric_info", "actors", "actor_list", "world", "ground_truth",
              "hidden_actors", "scenario_actors", "oracle_pose", "future_path")


def test_g2_python38_and_sensor_privilege_audit():
    paths = sorted((ROOT / "src/hegel_contingency/v6").glob("*.py"))
    paths += [Path(state.__file__), Path(vad.__file__), Path(__file__)]
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf8"), filename=str(path), feature_version=(3, 8))
        for node in ast.walk(tree):
            if isinstance(node, ast.keyword):
                assert node.arg not in ("slots", "kw_only"), path
            if isinstance(node, ast.Name):
                assert node.id != "KW_ONLY", path
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
                assert node.value.id not in ("list", "dict", "set", "tuple", "frozenset"), path
            annotation = getattr(node, "annotation", None) or getattr(node, "returns", None)
            if annotation is not None:
                assert not any(isinstance(n, ast.BitOr) for n in ast.walk(annotation)), path

    source = Path(vad.__file__).read_text(encoding="utf8")
    tree = ast.parse(source, feature_version=(3, 8))
    for word in ("CarlaDataProvider", "get_actors", "cast_ray", "bounding_box", "hidden_actors"):
        assert word not in source
    metrics = []
    for node in ast.walk(tree):
        assert not isinstance(node, ast.BitOr)
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert node.value not in _FORBIDDEN
        if isinstance(node, ast.Attribute) and node.attr == "get_metric_info":
            metrics.append(node)
    assert len(metrics) == source.count("get_metric_info") == 1
    logger = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_log")
    assert metrics[0] in ast.walk(logger)
    assert vad.get_entry_point() == "HegelB2DV6VadAgent"
    old = object.__new__(vad_v5.HegelB2DVadAgent).sensors()
    new = object.__new__(vad.HegelB2DV6VadAgent).sensors()
    assert old == new and len(new) == 9
    assert sum(s["type"] == "sensor.camera.rgb" for s in new) == 6


def test_g2_vad_lidar_origin_applies_to_lane_fit_and_map_points():
    assert vad.PERCEPTION_ADAPTER_SPEC["lidar_to_ego_x_m"] == vad_v5._LIDAR2EGO[0, 3] == -.39
    # At ego forward zero the sloping lane is already .39 m past LiDAR zero.
    points = np.array([[[-2, 0], [-1, 4]], [[2, 0], [3, 4]]])
    detections = dict(map_pts_3d=points, map_labels_3d=[1, 2], map_scores_3d=[.95, .95])
    width, offset, valid, lines = vad._map_geometry(detections, .35, 0.)
    assert valid and width == pytest.approx(4. / math.hypot(1., .25))
    assert offset == pytest.approx(-.39 * .25 / math.hypot(1., .25))
    np.testing.assert_allclose(lines[0].points_xy, ((-.39, -2.), (3.61, -1.)))
    assert points[0, 0, 1] == 0


class _Replay:
    def __init__(self):
        self.features = []

    def infer(self, sensors, timestamp_ns, ego_lcf_feat_8):
        i = len(self.features)
        self.features.append(ego_lcf_feat_8)
        assert tuple(sensors) == vad_v5._SENSOR_IDS and timestamp_ns == 50000000*i
        # Express the same ego-relative scene in LiDAR (right, forward) metres.
        boxes = [[0., 5. + .39, 0., .3, .3, .5, -math.pi, 0., 0.]]
        labels = [5]
        if i < 4:
            boxes.append([3., 8.5-.4*i + .39, 0., 2., 5., 2., -math.pi, 0., 0.])
            labels.append(1)
        elif 5 <= i <= 6:
            boxes.append([0., 8. + .39, 0., 2., 4., 1.5, -math.pi, 0., 0.])
            labels.append(0)
        detections = dict(
            boxes_3d=np.asarray(boxes), labels_3d=np.asarray(labels), scores_3d=np.full(len(labels), .95),
            map_pts_3d=np.array([[[-1.8, -4.], [-1.8, 20.]], [[1.8, -4.], [1.8, 20.]]]),
            map_labels_3d=np.array([1, 2]), map_scores_3d=np.array([.95, .95]))
        step = [0. if i < 7 else .04, 4.125]
        return dict(ego_fut_preds=np.tile(step, (6, 6, 1)).astype(np.float32), command_near=4,
                    local_command_xy=[.5, 15.], pts_bbox=detections)


def _vad_frame(i, variant):
    frame = {name: (i, np.full((3, 4, 4), n, np.uint8))
             for n, name in enumerate(vad_v5._SENSOR_IDS[:6])}
    frame.update(SPEED=(i, {"speed": 8.}), GPS=(i, np.array([42., 2., 0.])),
                 IMU=(i, np.array([0.]*6+[math.pi/2])))
    frame.update({name: (i, variant) for name in _FORBIDDEN})
    return frame


def _telemetry(path, arm, count):
    data = json.loads(path.read_text(encoding="utf8"))
    assert data["arm_name"] == arm and data["schema"] == "hc-ipc/2"
    if evaluator is not None:
        counts = evaluator._ContractAudit().add(data)
        assert counts["total_steps"] == count and counts["feedback_failures"] == 0
        assert counts["actual_override_steps"] == counts["override_steps"]
    summary = data["summary"]
    assert summary["total_steps"] == sum(summary["shield_status_counts"].values()) == count
    for k in ("mean_plan_ms", "p95_plan_ms", "mean_step_ms", "mean_speed_mps"):
        assert summary[k] >= 0.
    for k in PREPARATION_STAGES:
        assert summary["opportunity_chain"][k] == sum(r["opportunity_chain"][k] for r in data["steps"])
    for row in data["steps"]:
        assert row["feedback_ok"] is True and row["shield_status"]
        assert row["u_applied"] == row["u_feedback"] == row["u_verified"] == row["u_issued"]
        chain = row["opportunity_chain"]
        assert chain["selected"] == chain["issued"] == chain["feedback"] == (
            row["selected_contract_id"] is not None)
        if chain["selected"]:
            assert chain["proposed"] and chain["verified"] and row["contract_mapped"]
            assert row["selected_contract_id"] in row["candidate_contract_ids"]
        assert row["overlay_override"] == (row["u_base"] != row["u_applied"])
        assert row["step_ms"] >= row["plan_ms"] >= 0.
        assert row["speed_mps"] > 0.
    return data


def _vad_replay(tmp_path, monkeypatch, arm, variant=0):
    monkeypatch.setattr(vad, "carla", None)
    monkeypatch.delenv("SAVE_PATH", raising=False)
    config = tmp_path / (arm+".json")
    config.write_text(json.dumps(dict(arm=arm, telemetry_dir=str(tmp_path / arm))))
    agent = object.__new__(vad.HegelB2DV6VadAgent)
    backend = _Replay()
    agent.get_metric_info = Mock(return_value={"variant": variant})
    agent.setup(str(config)+"+RouteScenario_42_rep0", vad_backend=backend)
    assert agent.track == vad.Track.SENSORS
    count, trace = 18, []
    with patch.object(agent.adapter, "apply_feedback", wraps=agent.adapter.apply_feedback) as commits:
        for i in range(count):
            before = agent.adapter.controller_memory_digest
            control = agent.run_step(_vad_frame(i, variant), 1000.+i*.05)
            obs = agent.last_observation
            assert obs.native_controller_state_digest == before
            assert obs.ego.geometry_valid and len(obs.map_polylines) == 2
            assert commits.call_count == i+1 and agent.adapter._pending is None
            assert len(agent.adapter.prev_control_cache) == min(i+1, 10)
            assert agent.adapter.prev_control_cache[-1] == control == agent.adapter.last_receipt.u_applied
            agent.adapter.last_receipt.verify_trace(causal_state=agent.adapter.last_causal_state)
            assert backend.features[-1] == (float.fromhex(trace[i-10][0][2]) if i >= 10 else 0.)
            if i < 4:
                track, = obs.tracks
                assert track.occluder_capable and track.center_xy == pytest.approx((8.5-.4*i, 3.))
                assert obs.native_trajectory_xy[0] == (4.125, 0.)
            elif i == 4:
                assert not obs.tracks
            if agent.controller is not None:
                _check(obs, agent.last_receipt)
                assert agent.previewer.u_feedback == agent.last_receipt.u_verified
            else:
                assert agent.adapter.last_receipt.u_base == control
            bits = tuple(float.hex(float(x)) for x in (control.throttle, control.brake, control.steer))
            trace.append((bits, agent.adapter.controller_memory_digest, agent.adapter.last_receipt.trace_digest))
    agent.destroy()
    assert agent.get_metric_info.call_count == count
    data = _telemetry(agent.telemetry_path, arm, count)
    assert data["track"] == "B2D-N" and data["summary"]["n_traffic_cone_raw"] == count
    assert all(row["u_observed_applied"] is None for row in data["steps"])
    assert data["summary"]["mean_vad_infer_ms"] >= 0.
    assert all(r["n_traffic_cone_raw"] == 1 and r["vad_infer_ms"] >= 0. for r in data["steps"])
    if arm in ("VAD", "VAD_DISABLED"):
        assert data["summary"]["override_steps"] == 0
    else:
        assert data["summary"]["override_steps"] > 0
    return trace, data


def test_g2_vad_disabled_bit_identity_and_sensor_extras(tmp_path, monkeypatch):
    base, _ = _vad_replay(tmp_path, monkeypatch, "VAD")
    disabled, _ = _vad_replay(tmp_path, monkeypatch, "VAD_DISABLED")
    assert base == disabled
    alternate, _ = _vad_replay(tmp_path, monkeypatch, "VAD_DISABLED", variant=42)
    assert disabled == alternate


@pytest.mark.parametrize("suffix", ["emg", "viscap", "geom", "full", "full_fixed_delay", "full_shuffled",
                                    "full_sep", "geom_sep", "full_sep_fixed_delay", "full_sep_shuffled"])
def test_g2_vad_end_to_end_pid_and_telemetry(tmp_path, monkeypatch, suffix):
    arm = "VAD_V6_" + suffix
    trace, data = _vad_replay(tmp_path, monkeypatch, arm)
    if suffix in ("geom", "full"):
        assert data["steps"][0]["opportunity_chain"]["selected"]
    other, _ = _vad_replay(tmp_path, monkeypatch, arm, variant=7)
    assert other == trace


@pytest.mark.parametrize("label,type_id,attributes", [
    ("Bicycle", "vehicle.test", {"base_type": "bicycle"}),
    ("Motorcycle", "vehicle.test", {"base_type": "motorcycle"}),
    ("Rider", "vehicle.kawasaki.ninja", {}),
])
def test_g2_state_two_wheeler_first_hit(monkeypatch, label, type_id, attributes):
    from enum import Enum

    class Point(SimpleNamespace):
        def distance(self, other):
            return math.dist(state.fixtures.xyz(self), state.fixtures.xyz(other))

    def actor(number, kind, x, attrs):
        def translate(point):
            point.x += x

        tf = SimpleNamespace(location=Point(x=x, y=0., z=0.), rotation=SimpleNamespace(yaw=0.),
                             transform=translate)
        box = SimpleNamespace(location=Point(x=0., y=0., z=1.), extent=Point(x=1., y=.4, z=1.),
                              rotation=tf.rotation)
        return SimpleNamespace(id=number, type_id=kind, attributes=attrs, bounding_box=box,
                               get_transform=lambda: tf, get_location=lambda: tf.location,
                               get_velocity=lambda: Point(x=3., y=0., z=0.))

    labels = Enum("CityObjectLabel", "Bicycle Motorcycle Rider")
    monkeypatch.setattr(state, "carla", SimpleNamespace(Location=Point, CityObjectLabel=labels))
    ego, bike = actor(1, "vehicle.ego", 0., {}), actor(2, type_id, 10., attributes)
    hit = SimpleNamespace(label=getattr(labels, label), location=Point(x=10., y=0., z=1.))
    world = SimpleNamespace(get_actors=lambda: [ego, bike], cast_ray=Mock(return_value=[hit]))
    agent = object.__new__(state.HegelB2DV6StateAgent)
    agent.step, agent.ray_origin, agent.max_actor_range_m = 0, (0., 0.), 80.
    tracks, _ = agent._visible(world, ego, ego.get_transform())
    track, = tracks
    assert track.classification == "cyclist" and not track.occluder_capable
    assert world.cast_ray.call_count == 1
    # A nearer return or a conflicting label at the same distance still blocks the ray.
    for x in (5., 10.):
        blocker = SimpleNamespace(label="Wall", location=Point(x=x, y=0., z=1.))
        world.cast_ray.return_value = [hit, blocker]
        assert agent._visible(world, ego, ego.get_transform()) == ([], [])


def _lane_waypoint(x=0., lane_id=-1, width=3.5, left=None, right=None):
    tf = SimpleNamespace(location=SimpleNamespace(x=x, y=0.), rotation=SimpleNamespace(yaw=0.))
    return SimpleNamespace(transform=tf, lane_width=width, lane_type="Driving", is_junction=False,
                           road_id=4, section_id=0, lane_id=lane_id,
                           get_left_lane=lambda: left, get_right_lane=lambda: right)


def test_g2_state_lane_edges_skip_junctions_and_recognize_driving_neighbors(monkeypatch):
    monkeypatch.setattr(state, "carla", SimpleNamespace(LaneType=SimpleNamespace(Driving="Driving")))
    adjacent, sidewalk = _lane_waypoint(lane_id=1), SimpleNamespace(lane_type="Sidewalk")
    route = []
    for x in range(6):
        wp = _lane_waypoint(x, left=adjacent, right=sidewalk)
        wp.is_junction = x in (2, 3)
        wp.left_lane_marking = SimpleNamespace(type="Solid")
        wp.right_lane_marking = SimpleNamespace(type="Broken")
        route.append((wp, None))
    tf = route[0][0].transform
    lines = state._lane_lines(tf, tf.location, route)
    assert [(line.lane_class, line.points_xy) for line in lines] == [
        ("divider", ((0., -1.75), (1., -1.75))),
        ("boundary", ((0., 1.75), (1., 1.75))),
        ("divider", ((4., -1.75), (5., -1.75))),
        ("boundary", ((4., 1.75), (5., 1.75))),
    ]
    # Lightweight waypoints expose only paint, with no lane graph.
    for (wp, _), marking in zip(route, ("Broken", "NONE", "None")):
        del wp.get_left_lane, wp.get_right_lane
        wp.is_junction = False
        wp.right_lane_marking.type = marking
    lines = state._lane_lines(tf, tf.location, route[:3])
    assert [line.lane_class for line in lines] == ["boundary", "divider"]


def test_g2_state_drivable_bounds_include_one_opposite_lane_and_stop_at_cycles(monkeypatch):
    monkeypatch.setattr(state, "carla", SimpleNamespace(LaneType=SimpleNamespace(Driving="Driving")))
    opposing = _lane_waypoint(lane_id=1, width=3., right=_lane_waypoint(lane_id=2))
    left = _lane_waypoint(lane_id=-1, left=opposing)
    opposing.get_left_lane = Mock(side_effect=AssertionError("opposing lane faces the other way"))
    right = _lane_waypoint(lane_id=-3, right=_lane_waypoint(lane_id=-2))
    near = _lane_waypoint(lane_id=-2, left=left, right=right)
    assert state._drivable_bounds(near, near.lane_width, .25) == (-8.5, 5.)
    near.is_junction = True
    assert state._drivable_bounds(near, near.lane_width, .25) == (-8.5, 6.)
    chain = None
    for lane_id in range(-6, 0):
        chain = _lane_waypoint(lane_id=lane_id, right=chain)
    assert state._drivable_bounds(chain, chain.lane_width, 0.) == (-1.75, 15.75)


@pytest.mark.parametrize("arm", ["B0", "B0_V6_emg", "B0_V6_viscap", "B0_V6_geom", "B0_V6_full",
                                 "B0_V6_full_sep"])
def test_g2_state_raycast_native_pid_and_telemetry(arm, driver, tmp_path, monkeypatch):
    monkeypatch.setattr(state, "carla", state_v5.carla)
    monkeypatch.setattr(state, "CarlaDataProvider", state_v5.CarlaDataProvider)
    assert state.get_entry_point() == "HegelB2DV6StateAgent"
    agent = object.__new__(state.HegelB2DV6StateAgent)
    agent.__dict__.update(driver.__dict__)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(dict(arm_name=arm, telemetry_dir=str(tmp_path / arm))))
    agent.setup(str(config)+"+RouteScenario_91_rep0")
    assert agent.track == state.Track.MAP
    for i in range(3):
        control = agent.run_step({}, i*.05)
        if i == 0:
            # The evaluator applies the returned control between callbacks.
            # An independent reading can differ from the issued command.
            observed = SimpleNamespace(throttle=.125, brake=0., steer=-.25)
            monkeypatch.setattr(agent.hero_actor, "get_control", lambda: observed, raising=False)
        obs = agent.last_observation
        assert agent.planner.memory.tick_count == i+1
        assert obs.ego.geometry_source == "map" and len(obs.map_polylines) == 2
        visible, = obs.tracks
        assert visible.occluder_capable and visible.center_xy == (10., 0.)
        assert visible.velocity_xy == (5., 0.) and visible.yaw_rad == 0.
        assert (visible.length_m, visible.width_m) == (4., 2.)
        if arm == "B0":
            assert (control.throttle, control.brake, control.steer) == obs.native_command
        else:
            _check(obs, agent.last_receipt)
            assert agent.previewer.u_feedback == agent.last_receipt.u_issued
    agent.destroy()
    assert len(json.loads(agent.metric_path.read_text())) == 3
    data = _telemetry(agent.telemetry_path, arm, 3)
    assert data["track"] == "B2D-S" and "junction_completion" in data
    assert [r["u_observed_applied"] for r in data["steps"]] == [vars(observed), vars(observed), None]
