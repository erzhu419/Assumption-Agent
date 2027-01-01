"""Stage R0 offline causal checks for V6.2 Design A."""
from dataclasses import replace
import math
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import pytest

from hegel_contingency.canonical import canonical_digest
from hegel_contingency.track_n_vad import VadContingencyAdapter, vad_xy_to_carla_local
from hegel_contingency.v6 import preparation_value as pv
from hegel_contingency.v6 import (
    BrakingPlantEnvelope, CandidateAction, ControlCommand, DirectControlPreviewer,
    EgoStateV6, InformationTimingModel, ObservationV6, TrackV6, V6Controller,
    VadNativePreviewer, VisibilitySpeedEnvelope, build_contingency_candidates, direct_action,
    evaluate_crossing_clearance, evaluate_preparation_v62, extract_occlusion_loci,
    resolution_weights, rollout_bank, verify_joint_continuation, verify_rollouts,
)
from hegel_contingency.v6.crossing_clearance import verify_joint_continuations

with patch.object(sys, "path", sys.path.copy()):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/hegel_contingency"))
    from b2d_v6_prospective_eval import validate_telemetry
    from b2d_v6_vad_agent import execution_row, telemetry_summary


def _obs(i=0, tracks=(), v=8., command=(0., 0., 0.), **kwargs):
    return ObservationV6(capture_frame=i, decision_frame=i, decision_ns=i*50_000_000,
                         ego=EgoStateV6(speed_mps=v), tracks=tracks, native_command=command, **kwargs)


def _van(x=6., y=3.):
    return TrackV6(track_id="van", center_xy=(x, y), velocity_xy=(0., 0.),
                   classification="vehicle", occluder_capable=True, length_m=5.)


def _straight_vad(speed, step, *tracks):
    adapter = VadContingencyAdapter()
    preview = VadNativePreviewer(adapter, target_vad_xy=(0., 15.))
    path = vad_xy_to_carla_local(np.cumsum([[0., step]] * 6, axis=0))
    obs = _obs(v=speed, tracks=tracks, command=preview.preview_base(path, speed),
               native_trajectory_xy=path, native_controller_state_digest=adapter.controller_memory_digest)
    return preview, obs


def _turn(*traffic, van_x=6.):
    radius = 16.4
    path = tuple((radius*math.sin(z/radius), radius*(math.cos(z/radius)-1.))
                 for z in range(1, 37))
    return _obs(tracks=(_van(van_x, -5.8),)+traffic, command=(0., 0., -.25),
                route_waypoints_local=path)


def _incoming(distance, station=10):
    # A vehicle crossing along the normal to the curved native path.
    angle = station/16.4
    normal = np.array([math.sin(angle), math.cos(angle)])
    point = _turn().route_waypoints_local[station-1]
    return TrackV6(center_xy=point-distance*normal, yaw_rad=math.pi/2-angle,
                   velocity_xy=15.*normal, classification="vehicle")


def test_same_turn_responds_to_occupancy_instead_of_steering():
    # At 4 m only immediate preparation preserves feasibility.
    empty = _turn(van_x=4.)
    early = _turn(_incoming(4.5), van_x=4.)
    late = _turn(_incoming(43.), van_x=4.)
    assert empty.route_waypoints_local == early.route_waypoints_local == late.route_waypoints_local
    assert empty.native_command == early.native_command == late.native_command == (0., 0., -.25)
    free, passed, blocked = (V6Controller("full_v62").step(obs) for obs in (empty, early, late))
    assert free.opportunity_chain["selected"] and passed.opportunity_chain["selected"]
    assert free.u_issued == passed.u_issued and free.u_issued.brake > 0.
    assert blocked.selected_action_id == "a_base" and not blocked.overlay_override
    reasons = blocked.first_rejection_reason_by_candidate
    assert reasons[free.selected_action_id] == "crossing_clearance/overlap"
    assert reasons["yield/dv1.5"] == "crossing_clearance/dwell"
    assert V6Controller("full_v62_no_clear").step(late).u_issued == free.u_issued
    assert V6Controller("full_v62_wlf_gate").step(late).u_issued == blocked.u_issued


def test_turn_with_safe_wait_preserves_native_despite_feasibility_diagnostic():
    for scene in (_turn(), _turn(_incoming(4.5)), _turn(_incoming(43., station=18))):
        controller = V6Controller("full_v62")
        receipt = controller.step(scene)
        value = controller.last_value
        assert value.loses_feasibility and value.preferred and min(value.j_wait) < value.j_m
        assert not value.safety_gain and receipt.selected_action_id == "a_base"


def test_crossing_entry_before_stop_inside_sample_interval():
    crossing = TrackV6(center_xy=(13.07, -31.2), yaw_rad=math.pi/2,
                       velocity_xy=(0., 12.), classification="vehicle")
    preview, obs = _straight_vad(8.04, 5., _van(5., 4.), crossing)
    receipt = V6Controller("full_v62", preview).step(obs)
    assert receipt.first_rejection_reason_by_candidate["yield/dv4.5"] == "crossing_clearance/overlap"
    assert receipt.selected_action_id == "a_base" and not receipt.overlay_override


def test_committed_margin_dwell_and_upstream_yield():
    t = np.arange(81)*.05
    reference = 8.*t
    slowed = reference - 2.*np.minimum(1.5, t)**2 - 6.*np.maximum(0., t-1.5)
    stopped = 8.*np.minimum(2., t)-2.*np.minimum(2., t)**2

    def evaluate(obs):
        return evaluate_crossing_clearance(obs, obs.tracks, reference,
                                           np.stack((reference, slowed, stopped)), BrakingPlantEnvelope())

    same, slow, stop = evaluate(_turn(_incoming(43.)))
    assert same.admissible and same.min_gap_m_or_s > 0. and same.dwell_delta_s == 0.
    assert not slow.admissible and slow.min_gap_m_or_s < 0. and slow.dwell_delta_s > 0.
    assert not stop.admissible and stop.dwell_delta_s > 0.
    upstream = _turn(_incoming(43., station=18), van_x=4.)
    assert all(row.admissible for row in evaluate(upstream))
    assert V6Controller("full_v62").step(upstream).opportunity_chain["selected"]
    # The same upstream geometry is committed if full braking hits a follower.
    follower = TrackV6(center_xy=(-8., 0.), velocity_xy=(8., 0.), classification="vehicle")
    followed = _turn(_incoming(43., station=18), follower, van_x=4.)
    assert evaluate(followed)[0].min_gap_m_or_s < 0.
    creeping, = evaluate_crossing_clearance(followed, followed.tracks, reference,
                                            np.array([.8*reference]), BrakingPlantEnvelope())
    assert not creeping.admissible


def test_supported_path_ends_at_last_native_point():
    obs = _turn(_incoming(43.))
    t = np.arange(81)*.05
    plant = BrakingPlantEnvelope()

    def evaluate(scene):
        return evaluate_crossing_clearance(scene, scene.tracks, 8.*t, np.array([6.*t]), plant)[0]

    unsupported = replace(obs, native_trajectory_xy=((.1, 0.), (.2, 0.)))
    denied = evaluate(unsupported)
    assert not denied.supported and denied.reason == "crossing_clearance/unsupported"
    assert evaluate(replace(unsupported, tracks=(_van(),))).admissible
    # A short but supported path contains no evidence of a crossing farther
    # down its tangent. If it ends *inside* the zone no exit may be inferred.
    short = replace(obs, native_trajectory_xy=obs.route_waypoints_local[:3])
    assert evaluate(short).admissible and evaluate(short).supported
    truncated = replace(obs, native_trajectory_xy=obs.route_waypoints_local[:10])
    assert evaluate(truncated).min_gap_m_or_s <= 0.


def test_emergence_starts_a_fresh_confirmation_clock():
    obs = _obs(tracks=(_van(),), measurement_age_s=.07)
    locus, = extract_occlusion_loci(obs)
    t = np.arange(81)*.05
    x = np.stack((8.*t, 8.*t, 6.*t, 0.*t))[None]
    emergence = np.array([0., 1.8])

    def estimate(mode, site=locus):
        return InformationTimingModel(mode, seed=7).estimate_bank_from_emergence(
            obs, site, t, x, 0.*x, emergence)

    geometric = estimate("geometric")
    survival = estimate("survival")
    assert geometric.shape == (1, 4, 2)
    assert geometric[0, 0, 0] < emergence[1]
    np.testing.assert_allclose(geometric[0, :3, 1], 1.8 + .07 + .10)
    np.testing.assert_allclose(survival, geometric + .10)
    assert np.isinf(survival[0, 3]).all()
    np.testing.assert_allclose(estimate("fixed_delay")[0, 0], emergence + .60 + .17)
    cut_in = replace(locus, hazard_class="cut_in_vehicle")
    np.testing.assert_allclose(estimate("survival", cut_in)[0, 3], emergence + .27)
    assert np.isinf(estimate("geometric", replace(locus, track_index=-1, edge_xy=None))).all()
    shuffled = estimate("shuffled")
    np.testing.assert_array_equal(shuffled, estimate("shuffled"))
    np.testing.assert_array_equal(np.isinf(shuffled), np.isinf(survival))
    np.testing.assert_array_equal(np.unique(shuffled), np.unique(survival))
    np.testing.assert_array_equal(shuffled[0, 0], shuffled[0, 1])


def test_los_recloses_and_reopens_between_samples():
    obs = _obs()
    locus, = extract_occlusion_loci(_obs(tracks=(_van(),)))
    locus = replace(locus, track_index=-1, emergence_xy=(10., 0.), edge_xy=(5., 1.))
    t = np.arange(4.)
    # The edge is 1 m off the ray at even ticks and on it at odd ticks.
    # With a 0.5 m reveal threshold the two openings end at 0.5 and 2.5.
    y = np.array([0., 2., 0., 2.])
    emergence = [.25, .75, 1.25, 1.75, 2.25, 2.75, 3.1]
    times = InformationTimingModel().estimate_bank_from_emergence(
        obs, locus, t, 0.*y, y, emergence)
    np.testing.assert_allclose(times, [.35, 1.6, 1.6, 1.85, 2.35, np.inf, np.inf])


def test_duplicate_executable_cap_cannot_change_mass_or_policy():
    obs = _obs(tracks=(_van(),), command=(.75, 0., 0.))
    loci = extract_occlusion_loci(obs)
    plant = BrakingPlantEnvelope()
    bank = build_contingency_candidates(obs, loci, plant)
    # Different cap/ramp and quadrature weight, identical first command.
    cap = replace(VisibilitySpeedEnvelope(plant).build(obs, loci), speed_cap_mps=7.4)
    commands = tuple(direct_action(obs, c, plant).command for c in bank+(cap,))
    assert bank[0].delta_v != cap.delta_v
    assert commands[0].brake == pytest.approx(commands[-1].brake)
    weights = resolution_weights(bank+(cap,), commands=commands)
    np.testing.assert_allclose(weights[:-1], resolution_weights(bank))
    assert weights[-1] == 0. and weights.sum() == pytest.approx(1.)
    clean = evaluate_preparation_v62(obs, loci, bank)
    assert clean == evaluate_preparation_v62(obs, loci, bank+(cap,))
    with patch.object(VisibilitySpeedEnvelope, "build", return_value=cap):
        ctrl = V6Controller("full_v62")
        receipt = ctrl.step(obs)
    assert "viscap" not in receipt.candidate_contract_ids
    assert ctrl.last_value == clean and receipt.selected_action_id == clean.contract.contract_id
    separate = V6Controller("full_v62").step(obs)
    assert "viscap" in separate.candidate_contract_ids
    actual = VisibilitySpeedEnvelope(plant).build(obs, loci)
    mass = resolution_weights(bank+(actual,), commands=commands[:-1]+(
        direct_action(obs, actual, plant).command,))
    assert mass[-1] > 0. and mass.sum() == pytest.approx(1.)


def test_vad_viscap_matching_offset_and_native_cannot_change_action_mass():
    vans = (_van(4., 3.), replace(_van(13.5, 3.7), track_id="van2"))
    preview, obs = _straight_vad(4.75, 3., *vans)
    loci = extract_occlusion_loci(obs)
    bank = build_contingency_candidates(obs, loci)
    cap = VisibilitySpeedEnvelope().build(obs, loci)
    contracts = bank + (cap,)
    actions = preview.preview(obs, preventive=contracts)[-len(contracts):]
    commands = tuple(a.command for a in actions)
    assert actions[-2].action_id == "offset/-0.35" and actions[-1].action_id == "viscap"
    assert commands[-2] == commands[-1] == ControlCommand(.75, 0., 0.)
    assert commands[-1].as_tuple() == obs.native_command
    assert resolution_weights(contracts, commands=commands)[-1] == 0.
    clean = evaluate_preparation_v62(obs, loci, bank, commands=commands[:-1])
    with_cap = evaluate_preparation_v62(obs, loci, contracts, commands=commands)
    assert clean.delta_a_max > 0. and with_cap.delta_a_max == clean.delta_a_max
    # Even without an offset in the bank, native already represents this cap.
    no_offset = evaluate_preparation_v62(obs, loci, bank[:-1], commands=commands[:-2])
    assert evaluate_preparation_v62(obs, loci, bank[:-1]+(cap,),
                                    commands=commands[:-2]+commands[-1:]) == no_offset
    preview, obs = _straight_vad(4.75, 3., *vans)
    receipt = V6Controller("full_v62", preview).step(obs)
    assert "viscap" not in receipt.candidate_contract_ids
    assert receipt.opportunity_chain["delta_a_max"] == clean.delta_a_max


def test_prefix_twins_diverge_only_after_a_visible_change():
    prefix = (_obs(tracks=(_van(8.5),)), _obs(1, (_van(8.1),)))
    person = TrackV6(center_xy=(7., 1.), velocity_xy=(0., -1.), length_m=.6,
                     width_m=.6, classification="pedestrian")

    def run(suffix):
        controller = V6Controller("full_v62")
        return [controller.step(obs) for obs in prefix+(suffix,)]

    seen = run(_obs(2, (_van(7.7), person)))
    empty = run(_obs(2, (_van(7.7),)))
    assert [r.digest for r in seen[:-1]] == [r.digest for r in empty[:-1]]
    assert [r.u_issued for r in seen[:-1]] == [r.u_issued for r in empty[:-1]]
    assert seen[-1].observation_digest != empty[-1].observation_digest
    assert seen[-1].shield_status == "NO_JOINT_FEASIBLE_ACTION"
    assert not seen[-1].opportunity_chain["proposed"]


def test_equal_ticks_must_choose_one_response_even_for_opposite_optima():
    # Clairvoyant per-world selection would wrongly report zero loss.
    hold = (np.zeros(1), np.zeros(1, bool), np.array([[np.inf, .1]]), np.array([[0., 9.]]))
    brake = (np.zeros(1), np.zeros(1, bool), np.array([[.1, np.inf]]), np.array([[8., 0.]]))

    def solve(ticks):
        return pv._grouped_response(np.array([ticks]), np.ones((1, 2), bool),
                                    np.array([0]), [hold, brake])

    loss, feasible, severity = solve([17, 17])
    assert loss[0] == severity[0] == 8. and not feasible[0]
    assert solve([16, 17])[0][0] == 0.


def test_delaying_information_only_removes_switches_and_censorship_keeps_root():
    obs = _obs(tracks=(_van(8.5),), command=(.5, 0., 0.))
    loci = extract_occlusion_loci(obs)
    bank = build_contingency_candidates(obs, loci)

    def losses(contracts, delay):
        clock = InformationTimingModel("fixed_delay", confirmation_latency_s=0., fixed_delay_s=delay)
        val = evaluate_preparation_v62(obs, loci, contracts, timing_model=clock)
        return np.array((val.j_prep, val.j_m)+val.j_wait)

    for roots in (bank, bank[:1]):
        early, late = losses(roots, .95), losses(roots, 1.05)
        assert np.all(early <= late+1e-10) and np.any(early < late-1e-6)

    site = replace(loci[0], edge_xy=None, track_index=-1)
    commands = tuple(direct_action(obs, c, BrakingPlantEnvelope()).command for c in bank)
    v, arc, offsets, native = pv._prefix(obs, (), 4.2, bank, commands)
    reveal = InformationTimingModel().estimate_bank_from_emergence(
        obs, site, pv._T, arc, offsets, pv.physical_emergence_bank(site)[0])
    assert np.isinf(reveal).all()
    weights = pv.LossWeights()
    reference = arc[0, -1, -1]
    root, violation = pv._common_loss(obs.ego, (v, arc), offsets, reference, None, weights)
    empty, hazard, feasible, severity = next(pv._separated_losses(
        obs, [(site, reveal)], v, arc, offsets, 4.2, native, reference, None,
        weights, post_emergence_clock=True))
    np.testing.assert_allclose(empty, root, atol=1e-10)
    np.testing.assert_allclose(hazard, root+severity, atol=1e-10)
    np.testing.assert_array_equal(feasible, ~violation & (severity == 0.))
    assert severity[0, -1] > 0.


def test_single_tail_must_remain_feasible_after_the_wait():
    obs = _obs()
    obs = replace(obs, ego=replace(obs.ego, stop_sign_dist_m=9.5))
    brake = CandidateAction("brake", ControlCommand(0., 1., 0.))
    immediate, wait = verify_joint_continuations(
        obs, obs.tracks, (), BrakingPlantEnvelope(), (brake, brake), wait_delays_s=(0., .25))
    assert immediate.admissible
    assert not wait.admissible and wait.reason == "terminal/stop_sign"


def test_joint_witness_checks_road_and_speed_on_the_executed_pulse():
    obs = _obs()
    obs = replace(obs, ego=replace(obs.ego, speed_limit_mps=8., geometry_valid=False))
    speeding = CandidateAction("accelerate", ControlCommand(.5, 0., 0.))
    lateral = CandidateAction("lateral", ControlCommand(0., .25, .1))
    fast, off_road = verify_joint_continuations(obs, (), (), BrakingPlantEnvelope(),
                                               (speeding, lateral))
    assert not fast.admissible and fast.reason == "terminal/speed_limit"
    assert not off_road.admissible
    assert off_road.full_brake_reason == off_road.sustained_partial_reason == "road/boundary"


def test_one_tail_must_satisfy_both_follower_and_stop_line():
    follower = TrackV6(center_xy=(-17., 0.), velocity_xy=(10., 0.), classification="vehicle")
    open_road = _obs(v=10., tracks=(follower,), command=(0., .25, 0.))
    obs = replace(open_road, ego=replace(open_road.ego, red_light_stop_dist_m=14.5,
                                         geometry_source="map"))
    proposal = CandidateAction("partial", ControlCommand(0., .25, 0.))
    # Reproduce the original single-delay diagnostic using the comparator's
    # own buffer. The V6.2 witness below uses .25 m and both delays.
    emergency = V6Controller("emg").step(obs)
    assert emergency.shield_status == "BASE_PASS" and emergency.min_rear_clearance_m > 0.
    bank = rollout_bank(obs.ego, (), (proposal.command,), BrakingPlantEnvelope(),
                        delay_ticks=0, rear_horizon_s=4., strong_tail_commanded=False)
    assert verify_rollouts(bank, obs.ego, obs.tracks).rear[0] == pytest.approx(-2.172, abs=.001)

    def witness(scene):
        return verify_joint_continuation(scene, scene.tracks, (), BrakingPlantEnvelope(), proposal)

    with patch("hegel_contingency.v6.crossing_clearance.verify_rollouts",
               wraps=verify_rollouts) as sweeps:
        result = witness(obs)
    full, partial = (call.args[0] for call in sweeps.call_args_list)
    assert full.x.shape[0] == partial.x.shape[0] == 4
    assert partial.x[1, 0, -1] == pytest.approx(19.807, abs=.001)
    assert (partial.x[:, 0, -1] > 14.5).all() and (partial.speed[..., -1] == 0.).all()
    np.testing.assert_array_equal(full.speed[..., :5], partial.speed[..., :5])
    assert not result.admissible and result.witness_tail_id == ""
    assert result.reason == result.full_brake_reason
    assert result.full_brake_reason.startswith("rear/")
    assert result.sustained_partial_reason == "terminal/red_light"
    assert witness(replace(obs, tracks=())).witness_tail_id == "full_brake"
    assert witness(open_road).witness_tail_id == "sustained_partial"


def test_joint_tail_keeps_its_own_follower_horizon_in_a_batch():
    follower = TrackV6(center_xy=(-21., 0.), velocity_xy=(10., 0.), vel_sigma_mps=.62,
                       classification="vehicle")
    obs = _obs(v=10., tracks=(follower,))
    plant = BrakingPlantEnvelope()
    partial = CandidateAction("partial", ControlCommand(0., .25, 0.))
    long_stop = CandidateAction("long", ControlCommand(0., .10, 0.))
    alone = verify_joint_continuation(obs, obs.tracks, (), plant, partial)
    together = verify_joint_continuations(obs, obs.tracks, (), plant, (partial, long_stop))
    assert alone.witness_tail_id == "sustained_partial" and together[0] == alone


def test_sparse_switches_match_dense_braking_and_curved_contact():
    follower = TrackV6(center_xy=(-17., 0.), velocity_xy=(10., 0.), classification="vehicle")
    obs = replace(_turn(follower), native_command=(0., .15, -.25))
    obs = replace(obs, ego=replace(obs.ego, stop_sign_dist_m=17.))
    site, = extract_occlusion_loci(obs)
    bank = build_contingency_candidates(obs, (site,))
    plant, weights = BrakingPlantEnvelope(), pv.LossWeights()
    actions = tuple(direct_action(obs, c, plant).command for c in bank)
    v, arc, offsets, native = pv._prefix(obs, (), 4.2, bank, actions)
    # Selected switches include both ends, the wait boundary and the
    # final partial interval of the emergency braking ramp.
    row, col, idx = np.indices(v.shape[:-1]+(6,)).reshape(3, -1)
    k = np.array([1, 11, 25, 43, 76, 80])[idx]
    reference, rear = arc[0, -1, -1], pv._rear_limit(obs)
    costs = pv._switch_costs(obs.ego, v, arc, offsets, row, col, k, 4.2, native,
                             reference, rear, weights)
    _, enter, leave = pv.physical_emergence_bank(site)
    first = np.ones(v.shape[:-1]+enter.shape)
    contacts = pv._response_contacts(obs, site, v, arc, offsets, enter, leave, first,
                                     row, col, k, 4.2, native, weights, False)
    branches = pv._continuations(v[row, col], arc[row, col], k, 4.2, native)
    for (cost, violation), (contact, severity), branch in zip(costs, contacts, branches):
        dense, invalid = pv._common_loss(obs.ego, branch, offsets[row, col], reference, rear, weights)
        x, y, yaw = pv._path_poses(obs, branch[1], offsets[row, col])
        _, hit = pv.signed_physical_gaps(pv._T, x, y, yaw, site, enter, leave, return_contact=True)
        np.testing.assert_allclose(cost, dense, atol=1e-10)
        np.testing.assert_array_equal(violation, invalid)
        np.testing.assert_allclose(contact, hit, atol=1e-10)
        np.testing.assert_allclose(severity, pv._contact_loss(branch[0][:, None], hit, weights))


def test_severity_gain_activates_without_a_binary_deadline():
    obs = _obs(tracks=(_van(),), command=(.75, 0., 0.))
    ctrl, ablated = V6Controller("full_v62"), V6Controller("full_v62_wlf_gate")
    receipt, gated = ctrl.step(obs), ablated.step(obs)
    value = ctrl.last_value
    assert value == ablated.last_value and value.witness_tail_id == "full_brake"
    assert not value.loses_feasibility and not value.critical_deadline and value.delta_a_max == 0.
    assert value.vop_t == pytest.approx(min(value.j_m, *value.j_wait)-value.j_prep)
    assert value.vop_t > .05 and value.safety_gain
    assert receipt.opportunity_chain["selected"] and receipt.u_issued.brake > 0.
    assert not receipt.opportunity_chain["waiting_loses_feasibility"]
    assert receipt.opportunity_chain["first_rejection_stage"] is None
    assert gated.opportunity_chain["proposed"] and gated.selected_action_id == "a_base"
    # The next jointly admissible root must be considered on its own merits.
    loci = extract_occlusion_loci(obs)
    bank = build_contingency_candidates(obs, loci)

    def veto(action, witness):
        return "road/boundary" if action.action_id == value.contract.contract_id else ""

    alternative = evaluate_preparation_v62(obs, loci, bank, physical_veto=veto)
    assert alternative.contract is not None and alternative.contract != value.contract
    assert alternative.j_prep > value.j_prep


def test_pure_comfort_advantage_cannot_trigger():
    # This shadow is beyond every reachable crossing. Inject only a common
    # cost advantage, leaving the actual contact and feasibility tests live.
    obs = _obs(tracks=(_van(36.),))
    controller = V6Controller("full_v62")
    original = pv._switch_costs

    def nuisance(*args):
        row, col = args[4:6]
        penalty = np.where((row == 0) & (col == 0), 0., 1.)
        return tuple((cost+penalty, violation) for cost, violation in original(*args))

    with patch.object(pv, "_switch_costs", nuisance):
        receipt = controller.step(obs)
    assert controller.last_value.vop_t > .05 and not controller.last_value.safety_gain
    assert receipt.opportunity_chain["preparation_feasible"]
    assert not receipt.opportunity_chain["proposed"] and receipt.selected_action_id == "a_base"


def test_infeasible_native_cannot_override_equally_safe_binding_wait():
    preview, obs = _straight_vad(7., 4., _van(17., 5.))
    controller = V6Controller("full_v62", preview)
    with patch.object(pv, "_safety_gain", wraps=pv._safety_gain) as gain:
        receipt = controller.step(obs)
    value = controller.last_value
    assert min(value.j_wait) < value.j_m and value.vop_t > .05
    outcomes, best, waiting = gain.call_args.args[:3]
    (feasible, severity), = outcomes
    assert not feasible[0, -1] and feasible[0, best] and feasible[waiting]
    assert severity[0, best] == severity[waiting] == 0.
    assert not value.safety_gain and not receipt.opportunity_chain["proposed"]
    assert receipt.selected_action_id == "a_base" and not receipt.overlay_override


def test_safety_gain_requires_each_tied_comparator_to_be_beaten():
    # Immediate preparation beats native on feasibility alone, but initially
    # has the same contact loss and feasibility as the winning wait.
    feasible = np.array([[True, False], [True, False]])
    severity = np.zeros((2, 2))
    costs = np.array([[0., 1.], [2., 2.]])

    def gain():
        return pv._safety_gain([(feasible, severity)], 0, (1, 0), costs, min(costs[0, 1], costs[1, 0]))

    assert gain()
    costs[1, 0] = 1. + 5e-10
    assert not gain()
    severity[1, 0] = 1e-6
    assert not gain()
    severity[1, 0] = 2e-6
    assert gain()
    feasible[0, 1] = True
    costs[1, 0] = 1. - 5e-10
    assert not gain()
    costs[1, 0] = .5
    assert gain()


@pytest.mark.parametrize("use_vad", [False, True])
def test_one_preview_commit_and_validated_execution_trace(use_vad):
    adapter = VadContingencyAdapter() if use_vad else None
    preview = VadNativePreviewer(adapter) if use_vad else DirectControlPreviewer()
    ctrl = V6Controller("full_v62", previewer=preview)
    path = tuple((4.125*j, 0.) for j in range(1, 7))
    rows = []
    with patch.object(preview, "preview", wraps=preview.preview) as previews, \
            patch.object(preview, "commit", wraps=preview.commit) as commits:
        for i, tracks in enumerate(((), (_van(),), (_van(),))):
            memory = adapter.controller_memory_digest if use_vad else ""
            base = preview.preview_base(path, 8.) if use_vad else (.75, 0., 0.)
            obs = _obs(i, tracks, command=base, native_trajectory_xy=path,
                       native_controller_state_digest=memory)
            if i == 2:
                obs = replace(obs, ego=replace(obs.ego, red_light_stop_dist_m=8.8))
            receipt = ctrl.step(obs)
            assert previews.call_count == commits.call_count == i+1
            assert commits.call_args.args[0].action_id == receipt.selected_action_id
            assert preview.u_feedback == receipt.u_issued and preview._pending_ns is None
            if use_vad:
                assert len(adapter.prev_control_cache) == i+1 and adapter._pending is None
                assert adapter.controller_memory_digest != memory
                adapter.last_receipt.verify_trace(causal_state=adapter.last_causal_state)
            row = execution_row(receipt, preview.u_feedback)
            chain = row["opportunity_chain"]
            assert row["contract_mapped"]
            assert chain["selected"] == chain["issued"] == chain["feedback"] == (
                row["selected_contract_id"] is not None)
            rows.append(dict(row, step=i, speed_mps=8., plan_ms=0., step_ms=0.))

    assert [r["phase"] for r in rows] == ["BASE", "PREPARING", "EMERGENCY"]
    assert rows[-1]["first_rejection_reason_by_candidate"]["a_base"] == "terminal/red_light"
    chain = rows[1]["opportunity_chain"]
    assert chain["selected"] and not chain["waiting_loses_feasibility"]
    assert chain["first_rejection_stage"] is None
    summary = telemetry_summary(rows)
    checked = validate_telemetry(dict(schema="hc-ipc/2", steps=rows, summary=summary))
    assert checked["preventive_steps"] == 1 and checked["override_steps"] == 2
    assert checked["opportunity_funnel_nested"]["selected"] == 0


def test_effective_bindings_and_receipts_are_deterministic():
    digests = set()
    for mode in ("full_v62", "full_v62_no_clear", "full_v62_wlf_gate"):
        controller = V6Controller(mode)
        binding = controller.binding_metadata()
        assert binding["effective_controller_mode"] == mode
        assert binding["separate_physical_clock"] is True
        assert binding["candidate_bank_digest"] == canonical_digest("v62_design_a_with_viscap")
        digests.add(binding["controller_config_digest"])
        obs = _obs(tracks=(_van(),))
        receipt = controller.step(obs)
        assert binding == controller.binding_metadata() == V6Controller(mode).binding_metadata()
        assert receipt.digest == V6Controller(mode).step(obs).digest
        assert pv.ContingencyReceipt.from_dict(receipt.to_dict()).digest == receipt.digest
        controller.timing_model.coefficients[0] += 1.
        changed = controller.binding_metadata()
        assert changed["timing_model_digest"] != binding["timing_model_digest"]
        assert changed["controller_config_digest"] == binding["controller_config_digest"]
    assert len(digests) == 3
    assert V6Controller("full_sep").binding_metadata()["candidate_bank_digest"] == canonical_digest(
        "v61_bank")


def test_release_and_visible_emergency_skip_voluntary_evaluation():
    obs = _obs(tracks=(_van(),), command=(.75, 0., 0.))
    stopped = replace(obs, ego=replace(obs.ego, red_light_stop_dist_m=8.8))
    expected = V6Controller("emg").step(stopped)
    controller = V6Controller("full_v62")
    with patch.object(pv, "evaluate_preparation_v62", side_effect=AssertionError("voluntary evaluation")):
        actual = controller.step(stopped)
        assert actual.selected_action_id == expected.selected_action_id
        assert actual.u_issued == expected.u_issued and not actual.opportunity_chain["selected"]
        controller.shield.release.state = "REASSESS"
        reassess = controller.step(replace(obs, decision_ns=50_000_000, decision_frame=1,
                                          capture_frame=1))
        assert not reassess.candidate_contract_ids and not reassess.opportunity_chain["proposed"]


def _urban(i):
    vehicles = ((11., 3., 0.), (24., -3.5, 7.), (-28., 0., 8.), (32., 0., 6.6),
                (15., -4., 0.), (60., -17., -7.), (25., 9., 0.), (38., -6., 0.),
                (45., -10., 1.), (-12., 12., 3.))
    tracks = tuple(TrackV6(center_xy=(x, y), velocity_xy=(vx, 0.), classification="vehicle",
                           track_id=str(j), occluder_capable=j < 2)
                   for j, (x, y, vx) in enumerate(vehicles))
    return _obs(i, tracks, command=(.25, 0., 0.), route_waypoints_local=((5., 0.), (45., 0.)))


def test_warmed_urban_step_and_empty_clearance_budget():
    controller = V6Controller("full_v62")
    samples = []
    for i in range(110):
        obs = _urban(i)
        start = perf_counter_ns()
        receipt = controller.step(obs)
        elapsed = (perf_counter_ns()-start)*1e-6
        assert receipt.opportunity_chain["active_loci_count"] == 2
        assert controller.last_value.witness_tail_id
        if i >= 10:
            samples.append(elapsed)
    mean = float(np.mean(samples))
    p95, p99 = np.percentile(samples, (95, 99))
    print("V6.2 urban 100 ticks mean=%.3f ms p95=%.3f ms p99=%.3f ms misses=%d" %
          (mean, p95, p99, sum(t > 50. for t in samples)))
    assert p95 < 45. and p99 < 50. and sum(t > 50. for t in samples) == 0
    scene = _turn()
    reference = 8.*pv._T
    proposals = np.tile(reference, (7, 1))
    plant = BrakingPlantEnvelope()
    start = perf_counter_ns()
    for _ in range(1000):
        results = evaluate_crossing_clearance(scene, scene.tracks, reference, proposals, plant)
    fast_ms = (perf_counter_ns()-start)*1e-9
    print("Empty crossing check mean=%.4f ms" % fast_ms)
    assert fast_ms < .05 and len(results) == 7 and all(r.admissible for r in results)
