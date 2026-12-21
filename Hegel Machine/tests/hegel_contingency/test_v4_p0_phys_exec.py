"""Offline V4 regressions for the pinned trigger, physical and sensor probes."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from hegel_contingency import contingency_arms as arms, locus_features
from hegel_contingency.ipc_protocol import make_step
from hegel_contingency.lattice import (
    BASE, GRID, GRID_V2, CorridorObstacle, Feasibility, KinematicEnvelope, NestedPolicyLibrary,
    OccluderBox, PolicyEvaluation, RearFollowerState, SceneGeometry, build_28_candidate_lattice_v2,
    build_nested_delay_library, committed_rear_gap, compare_backward_vs_forward, continuous_gap_follower_min_gap,
    continuous_gap_follower_step, evaluate_backward_library,
    evaluate_forward_library, recompute_reveal_time,
)
from hegel_contingency.locus_features import (
    B3ResidualModel, B3RuleSpec, DetectionBox, FrameDetections, extract_bound_front_snapshot,
    quantize_bp, temporal_features, track_s_history_to_frames,
)
from hegel_contingency.offline_synthesis import CausalPrefixView
from hegel_contingency.receipts import canonical_digest
from hegel_contingency.seal import PARTS, PolicySeal
from hegel_contingency.track_s import TrackSConfig, TrackSObservation
from hegel_contingency.tree_compile import compile_tree
from hegel_contingency.tree_runtime import quantize_snapshot
from hegel_contingency.triggers import (
    TriggerInputs, evaluate_action_consistent_trigger, evaluate_trigger,
)


CONFIG = TrackSConfig(ego_brake_mps2=6., ego_delay_s=.3, follower_brake_mps2=5., follower_delay_s=1.3)
SAFE = Feasibility.FEASIBLE
CONDITIONED = "candidate_conditioned"


def step(i=0, *, van=23., speed=13., rear=None, actor=None, side=(), vr=14., accel=0., van_y=3.5):
    ego = dict(speed_mps=speed, accel_mps2=accel, yaw_rad=0., lateral_offset_m=0.,
               speed_limit_mps=speed, curvature_inv_m=0., red_light_stop_dist_m=None)
    front, cues = [], []
    if van is not None:
        front.append(dict(kind="occluder", gap_m=van, lateral_m=van_y, speed_mps=0.))
        cues.append(dict(kind="occluder", score=1. - .4 * van / 30.))
    if actor:
        front.append(actor)
    back = [] if rear is None else [dict(kind="vehicle", gap_m=rear, speed_mps=vr)]
    return make_step(i * 50_000_000, ego, front, back, list(side), [[10., 0.]], cues)


def worker(arm="G6", **options):
    server = arms.UnifiedPolicyWorkerServer()
    server.handle(dict(cmd="reset", episode_id="v4", mode="contingency",
                       config=dict(asdict(CONFIG), arm=arm, **options)))
    return server


def drive(server, msg):
    offer = server.handle(msg)
    return server.handle(dict(cmd="feedback", applied=offer["u_selected"]))


def scene4655():
    ego = KinematicEnvelope(v0=12.113849278065107, y0=.23360123958000234, a0=.3143588601117291,
                            sigma=.10160071965176395, rho=.35437359977880006,
                            max_decel=6.017962048016789, j_max=8.806905012374775)
    actor = CorridorObstacle(56.74108176679692, 60.73046046699918, .5843283161107342,
                             2.926058633658887, 3.7581408257111732, -2.629157626935114)
    rear = RearFollowerState(2.7771954819502547, 11.149831852033405,
                             3.904718316102115, 2.4787755421454065)
    return SceneGeometry(ego, actor, rear, T=2.209770138709787)


def table(now=.4, later=.95, delayed_id=GRID[3].contract_id, delay=.25, base=.5):
    rows = (PolicyEvaluation(BASE, BASE, 0., SAFE, "verified", base),
            PolicyEvaluation("now", GRID[3].contract_id, 0., SAFE, "verified", now),
            PolicyEvaluation("later", delayed_id, delay, SAFE, "verified", later))
    pools = {d: {r.policy_id: (r.contract_id, r.utility) for r in rows
                 if r.contract_id == BASE or r.delay_s >= d} for d in (0., .25, .5, 1.)}
    return NestedPolicyLibrary(tuple(q.contract_id for q in GRID), pools, base, delay, evaluations=rows)


class ActionTests(unittest.TestCase):
    def test_pinned_scene_and_synthetic_defer(self):
        physical = build_nested_delay_library(scene4655())
        for library, prior, imm, wait in ((physical, .6, .5001365494855862, .510536594569286),
                                          (table(), 1., .4, .95)):
            legacy = evaluate_trigger("G6", TriggerInputs(3., prior, library, True))
            self.assertTrue(legacy.activate)
            decision = evaluate_action_consistent_trigger(library, prior)
            self.assertFalse(decision.activate)
            self.assertEqual((decision.status, decision.reason), ("DEFER", "delayed_option_superior"))
            self.assertAlmostEqual(decision.u_imm, imm)
            self.assertAlmostEqual(decision.w_wait_full, wait)
            self.assertAlmostEqual(decision.vop_d, imm - decision.j_050_full)
            if library is physical:
                self.assertEqual(decision.contract_id, "dv2/y0.4/full")
        # Exercise the worker selection path with the exact same bank and prior.
        with patch.object(arms, "build_nested_delay_library", return_value=physical), \
                patch.object(arms.UnifiedContingencyExecutor, "_prior", return_value=.6):
            result = drive(worker(action_consistent=True), step())
        self.assertEqual(result["trigger_status"], "DEFER")
        self.assertIsNone(result["selected_contract_id"])
        self.assertEqual(result["u_selected"], result["u_base"])

    def test_masks_cannot_create_urgency(self):
        for delay in (.25, .5):
            library = table(.8, .9, GRID[1].contract_id, delay)
            decision = evaluate_action_consistent_trigger(library, 1., mask=1 << 2)
            self.assertEqual((decision.status, decision.u_imm, decision.w_wait_full), ("DEFER", .8, .9))
            self.assertEqual(decision.j_050_full, .5 if delay == .25 else .9)
        library = table(.8, .76, GRID[1].contract_id, .5)
        decision = evaluate_action_consistent_trigger(library, 1., mask={GRID[3].contract_id})
        self.assertEqual(decision.reason, "insufficient_delay_gain")
        self.assertFalse(decision.activate)

    def test_strict_gains_and_uncertainty(self):
        bank = table(.8, .79)
        self.assertTrue(evaluate_action_consistent_trigger(bank, 1.).activate)
        for kwargs in (dict(guard_active=False), dict(mask=0), dict(eps_u=.005), dict(eps_exec=.01)):
            self.assertFalse(evaluate_action_consistent_trigger(bank, 1., **kwargs).activate)
        self.assertFalse(evaluate_action_consistent_trigger(table(.55, .5), 1.).activate)
        self.assertFalse(evaluate_action_consistent_trigger(replace(bank, complete=False), 1.).activate)

    def test_rounded_threshold_ties_defer(self):
        for base, reason in ((.09, "insufficient_base_gain"), (.02, "insufficient_delay_gain")):
            bank = table(.14, .09, delay=.5, base=base)
            result = evaluate_action_consistent_trigger(bank, 1.)
            self.assertEqual((result.activate, result.status, result.reason), (False, "DEFER", reason))
        self.assertTrue(evaluate_action_consistent_trigger(table(.140001, .09, delay=.5, base=.09), 1.).activate)


class PhysicsTests(unittest.TestCase):
    def parity(self, scene):
        with np.errstate(divide="raise", invalid="raise"):
            backward = evaluate_backward_library(scene, GRID_V2)
            forward = evaluate_forward_library(scene, GRID_V2)
        self.assertEqual(len(backward), 113)
        for b, f in zip(backward, forward, strict=True):
            self.assertNotEqual(b.status, Feasibility.SEARCH_UNRESOLVED)
            self.assertEqual((b.policy_id, b.status, b.reveal_time), (f.policy_id, f.status, f.reveal_time))
            self.assertAlmostEqual(b.rear_margin, f.rear_margin, places=9, msg=b.policy_id)
        return backward

    def test_pure_lateral_tight_rear_and_reveal_clock(self):
        self.assertEqual((len(GRID), GRID_V2[:25]), (25, GRID))
        self.assertEqual(GRID_V2, build_28_candidate_lattice_v2())
        self.assertEqual([q.contract_id for q in GRID_V2[25:]],
                         ["dv0/y-0.4/early", "dv0/y-0.4/full", "dv0/y0.4/early", "dv0/y0.4/full"])
        obs = TrackSObservation.from_step(step(van=45., rear=18., speed=17.))
        scene = arms.observation_to_scene_geometry(obs, CONFIG, rear_mode=CONDITIONED, follower_tail=True)
        rows = self.parity(scene)
        for q, row in zip(GRID_V2[25:], rows[25:29], strict=True):
            self.assertEqual(q.delta_v, 0.)
            self.assertEqual(row.status, Feasibility.PHYSICALLY_INFEASIBLE)
            self.assertLess(row.rear_gap, 0.)
            self.assertEqual(row.reveal_time, recompute_reveal_time(scene, q))
            r = row.reveal_time + CONFIG.ego_delay_s
            # The constant-rate evidence model alone misses the collision.
            expected = 18. + 17.*r + 17.**2/12. - 14.*(r + 1.6) - 14.**2/10. - 2.1
            self.assertGreater(expected, 0.)

    def test_delayed_follower_contacts_through_both_stops(self):
        # The two orderings of rear speed and rear gap in the 17 m/s probe
        # both collide. With v_r=18 the constant-rate model binds first.
        for v, van, vr, gap, index, expected in (
            (13., 25., 14., 18., 9, -5.49404819776),
            (17., 45., 18., 14., 25, -19.27666666667),
            (17., 45., 14., 18., 25, -9.05467621424),
            (13., 25., 14., 24., 9, -6.03502),
            (13., 25., 13., 18., 9, -5.54700619555),
        ):
            with self.subTest(v=v, vr=vr, gap=gap):
                msg = step(van=van, rear=gap, speed=v, vr=vr)
                scene = arms.observation_to_scene_geometry(TrackSObservation.from_step(msg), CONFIG,
                                                           rear_mode=CONDITIONED)
                row = self.parity(scene)[index]
                self.assertEqual((row.status, row.reason), (Feasibility.PHYSICALLY_INFEASIBLE, "rear"))
                self.assertGreater(row.front_margin, 0.)
                self.assertLess(row.rear_margin, 0.)
                self.assertAlmostEqual(row.rear_gap, expected)
                self.assertNotIn(row.policy_id, build_nested_delay_library(scene, GRID_V2).pools[0.])

    def test_delayed_follower_uses_prior_and_continues_after_ego_stop(self):
        # One delayed high-speed sample accelerates the follower for a tick.
        # Then it loses .25 m/s each tick, including after the last ego sample.
        args = ([0., 0.], [0., 0.], 1., 1., .05, 5.)
        self.assertAlmostEqual(continuous_gap_follower_min_gap(*args), 1. - .05*(.75+.5+.25))
        self.assertAlmostEqual(continuous_gap_follower_min_gap(*args, prior_history=[(2., 8.)]),
                               1. - .05*(1.1+.85+.6+.35+.1))

    def test_stopped_follower_resumes_during_ego_acceleration_then_collides(self):
        # Independent _GapFollower replay with 26 identical approach samples.
        for gap, expected in ((4.185986, -1.20509971703), (4.186, -1.20510296875)):
            with self.subTest(gap=gap):
                rear = RearFollowerState(gap, 0., 5., 1.3, evidence_delay_fn="candidate_evidence",
                                         prior_history=((3.9, gap),) * 26)
                scene = SceneGeometry(KinematicEnvelope(v0=3.9, a0=3.),
                                      CorridorObstacle(60., 61., -1., 1., 4.), rear)
                row = self.parity(scene)[25]
                self.assertEqual(row.contract_id, "dv0/y-0.4/early")
                self.assertEqual((row.status, row.reason), (Feasibility.PHYSICALLY_INFEASIBLE, "rear"))
                self.assertGreater(row.front_margin, 0.)
                self.assertAlmostEqual(row.rear_gap, expected)
                self.assertLess(row.rear_margin, 0.)
                self.assertNotIn(row.policy_id, build_nested_delay_library(scene, GRID_V2).pools[0.])

    def test_delayed_sample_can_restart_follower_after_both_have_stopped(self):
        # Only the last queued observation calls for acceleration. A replay
        # ending on either of the first two stationary ticks misses 5 mm.
        history = [(0., 1.), (0., 1.), (3., 10.)]
        gap = continuous_gap_follower_min_gap([0., 0.], [0., 0.], 1., 0., .15, 5.,
                                             prior_history=history)
        self.assertAlmostEqual(gap, 1. - .05 * .1)

    def test_negative_initial_acceleration_is_evidence_on_every_row(self):
        # Here the constant-rate bound is tighter than the proportional replay.
        scene = SceneGeometry(KinematicEnvelope(a0=-1.), CorridorObstacle(100., 101., -1., 1., 1.8),
                              RearFollowerState(18., 19., 5., 1.3))
        origin = self.parity(scene)
        conditioned = self.parity(replace(scene, rear=replace(scene.rear, evidence_delay_fn="candidate_evidence")))
        for original, actual in zip(origin, conditioned, strict=True):
            self.assertAlmostEqual(actual.rear_gap, original.rear_gap, msg=original.policy_id)

    def test_quintic_boundary_parity(self):
        scene = SceneGeometry(KinematicEnvelope(v0=13., y0=.4, sigma=.05),
                              CorridorObstacle(100., 101., -1., 1., 1.8), T=2.7)
        result = compare_backward_vs_forward(scene, GRID_V2)
        self.assertEqual(result.compared, 113)
        result.assert_exact_parity()

    def test_visible_pedestrian_does_not_remove_van(self):
        pedestrian = dict(kind="pedestrian", gap_m=17., lateral_m=1.2, speed_mps=0.)
        obs = TrackSObservation.from_step(step(van=9., van_y=-2.1, actor=pedestrian))
        box = OccluderBox(11.25, 16.75, -3.1, -1.1)
        scene = arms.observation_to_scene_geometry(obs, CONFIG)
        self.assertEqual(scene.solids, (box,))
        row = self.parity(scene)[25]
        self.assertEqual((row.reveal_time, row.status), (0., Feasibility.PHYSICALLY_INFEASIBLE))
        self.assertAlmostEqual(row.front_margin, -6.28)
        other = dict(obs.visible_front_tracks[0], gap_m=5., lateral_m=4.)
        multiple = replace(obs, visible_front_tracks=(other, *obs.visible_front_tracks))
        many = arms.observation_to_scene_geometry(multiple, CONFIG)
        self.assertEqual(len(many.solids), 2)
        self.assertAlmostEqual(self.parity(many)[25].front_margin, -6.28)
        leaf = dict(mode="PREP", dv="ZERO", lat="ANY", duration="EARLY", gate="STANDARD")
        tree = dict(schema="hegel-tree/1", library_version="v2", root=dict(leaf=leaf))
        with patch.object(Path, "read_bytes", return_value=json.dumps(tree).encode()):
            server = worker("HEGEL_TREE", discover_prior_probe=True, tree_json_path="tree.json",
                            library_version="v2")
        for i in range(16):
            result = drive(server, step(i*2, van=9., van_y=-2.1, actor=pedestrian))
        self.assertEqual(result["route_status"], "REQUEST")
        self.assertFalse(result["trigger_activate"])
        self.assertIsNone(result["selected_contract_id"])
        self.assertTrue(result["emergency_active"])

    def test_stationary_vehicle_remains_solid_in_benign_twin(self):
        vehicle = dict(kind="vehicle", gap_m=25., lateral_m=1.2, speed_mps=0.)
        obs = TrackSObservation.from_step(step(van=None, actor=vehicle))
        scene = arms.observation_to_scene_geometry(obs, CONFIG)
        row = self.parity(scene)[27]
        self.assertGreater(row.front_margin, 0.)
        self.assertEqual((row.status, row.reason), (Feasibility.PHYSICALLY_INFEASIBLE, "benign_solid"))

    def test_benign_solid_collision_excluded_from_every_pool(self):
        box = OccluderBox(30., 35., 1.2, 3.2)
        scene = SceneGeometry(KinematicEnvelope(v0=13.), CorridorObstacle(13.25, 14.25, -2., -.8, .4),
                              occluder=box)
        for test in (scene, replace(scene, occluder=None, extra_solids=(box,))):
            for forward in (False, True):
                bank = build_nested_delay_library(test, GRID_V2, forward=forward)
                row = bank.evaluations[27]
                self.assertEqual(row.contract_id, "dv0/y0.4/early")
                self.assertGreater(row.front_margin, 0.)
                self.assertEqual((row.status, row.reason, row.benign_utility),
                                 (Feasibility.PHYSICALLY_INFEASIBLE, "benign_solid", 0.))
                self.assertFalse(any(row.policy_id in pool for pool in bank.pools.values()))
                decision = evaluate_action_consistent_trigger(bank, .85, mask=(1 << 24) | (1 << 26))
                self.assertFalse(decision.activate)
                self.assertIsNone(decision.contract_id)

    def test_pure_shift_grazing_contact_and_opening(self):
        scene = SceneGeometry(KinematicEnvelope(v0=10.), CorridorObstacle(33., 34., -.4, 3., 1.),
                              occluder=OccluderBox(23., 26., .65, 4.))
        rows = self.parity(scene)
        self.assertAlmostEqual(rows[25].reveal_time, 1.4)
        self.assertLess(rows[25].reveal_time, rows[26].reveal_time)
        self.assertLess(rows[26].reveal_time, rows[0].reveal_time)
        for edge, safe in ((.6, False), (.600001, True)):
            test = replace(scene, occluder=replace(scene.occluder, y_lo=edge))
            self.assertEqual(self.parity(test)[25].status == SAFE, safe)

    def test_pinned_rear_clocks_and_verified_alternative(self):
        msg = step(rear=18.)
        obs = TrackSObservation.from_step(msg)
        legacy = drive(worker(follower_tail=True), msg)
        self.assertEqual(legacy["arbitration_reason"], "rear_gap_reject")
        self.assertAlmostEqual(legacy["hard_stop_rear_gap_m"], -6.016666666666666)
        scene = arms.observation_to_scene_geometry(obs, CONFIG, follower_tail=True)
        origin = [r for r in self.parity(scene)[1:25] if r.status == SAFE]
        self.assertEqual(len(origin), 6)
        self.assertAlmostEqual(max(r.rear_margin for r in origin), 2.36578944853333)
        # The pinned positive margin assumes a follower reacting from t=0.
        # The 0.5 m/s² evidence clock instead delays every positive-dv response.
        scene = replace(scene, rear=replace(scene.rear, evidence_delay_fn="candidate_evidence"))
        rows = self.parity(scene)[1:29]
        self.assertFalse(any(r.status == SAFE for r in rows))
        best = max(r.rear_margin for r in rows if r.front_margin > 0.)
        self.assertAlmostEqual(best, -11.32916404271222)
        options = dict(follower_tail=True, rear_mode=CONDITIONED, library_version="v2",
                       action_consistent=True)
        rejected = drive(worker(**options), msg)
        self.assertIsNone(rejected["selected_contract_id"])
        self.assertIsNone(rejected["rear_feasible"])
        # The delayed follower at 1.3 s still collides two metres farther out.
        self.assertIsNone(drive(worker(**options), step(van=25., rear=18.))["selected_contract_id"])
        # A quicker response can preserve a 1 m buffer even when an immediate
        # hard stop would be struck from behind.
        options.update(follower_tail=False, follower_delay_s=.8, rear_buffer_m=1.)
        server = worker(**options)
        msg = step(van=25., rear=18., vr=17.)
        scene = arms.observation_to_scene_geometry(TrackSObservation.from_step(msg), server.executor.config,
                                                   rear_mode=CONDITIONED)
        self.assertEqual(self.parity(scene)[9].status, SAFE)
        gentle = drive(server, msg)
        self.assertEqual(gentle["selected_contract_id"], "dv1/y0/early")
        self.assertAlmostEqual(gentle["rear_margin_m"], .12194979073183)
        self.assertTrue(gentle["rear_feasible"])
        self.assertLess(gentle["hard_stop_rear_gap_m"], 0.)
        # A deteriorating rear track rechecks the owned row, even on a trigger miss.
        unsafe = drive(server, step(1, van=25., rear=15., vr=19.))
        self.assertLess(unsafe["rear_margin_m"], 0.)
        self.assertEqual(unsafe["arbitration_reason"], "rear_gap_reject")
        self.assertEqual(unsafe["phase"], "PHYSICAL_FALLBACK")

    def test_committed_quintic_uses_only_remaining_suffix_at_half_second(self):
        server = worker(action_consistent=True, library_version="v2", rear_mode=CONDITIONED,
                        follower_delay_s=.8, rear_buffer_m=1.)
        # Original reference, sampled every 50 ms. The constant-rate follower
        # is still at its approach speed over this first half second.
        for i in range(11):
            t = i * .05
            u = t / 1.5
            x = 13.*t - 1.5*u**4*(2.5 - 3*u + u**2)
            v = 13. - u**3*(10 - 15*u + 6*u**2)
            a = -20.*u**2*(1.-u)**2
            msg = step(i, van=32.-x, rear=18.+x-17.*t, vr=17., speed=v, accel=a)
            row = drive(server, msg)
            self.assertTrue(row["rear_feasible"])
            self.assertEqual(row["selected_contract_id"], "dv1/y0/early")
        self.assertEqual(row["phase"], "COMMITTED")
        self.assertLess(server.executor._immediate["dv1/y0/early"].rear_margin, 0.)
        self.assertAlmostEqual(row["rear_margin_m"], .10373582503978)

    def test_suffix_only_credits_observed_braking(self):
        cfg = replace(CONFIG, follower_delay_s=.8, rear_buffer_m=1.)
        obs = TrackSObservation.from_step(step(32, van=32., speed=12., rear=16., vr=18.))
        scene = arms.observation_to_scene_geometry(obs, cfg, rear_mode=CONDITIONED)
        # At 1.6 s the early profile has ended. A missed brake cannot be
        # credited just because its scheduled onset is now in the past.
        self.assertLess(committed_rear_gap(scene, GRID[9], 1.6, 0.), 0.)
        self.assertGreater(committed_rear_gap(scene, GRID[9], 1.6, 0., evidence_age=1.), 1.1)

    def test_continuous_follower_releases_after_one_tick(self):
        gap, speed = 18.9, 13.
        history = [(gap, speed)] * 26
        speeds = []
        for i in range(250):
            ego = 13. - (.05 * 6. * .05 if i == 0 else 0.)
            history.append((gap, ego))
            delayed_gap, delayed_ego = history[i]
            gap, speed = continuous_gap_follower_step(
                gap, ego, speed, b_f=5., rho_f=1.3, dt=.05, delayed_gap_m=delayed_gap,
                delayed_v_ego=delayed_ego, target_speed_mps=13.)
            speeds.append(speed)
        self.assertAlmostEqual(speeds[25], 13.)
        self.assertLess(speeds[26], 13.)
        self.assertGreater(min(speeds), 12.9)
        self.assertAlmostEqual(speed, 13., places=5)


class FrontChannelTests(unittest.TestCase):
    def test_offline_and_runtime_edge_cut_match(self):
        self.assertEqual([quantize_bp(v) for v in (-.1, .00005, .93495, 1.1)], [0, 1, 9350, 10000])
        for invalid in (True, "0.5", float("nan"), float("inf"), -float("inf")):
            with self.assertRaises(ValueError):
                quantize_bp(invalid)
            self.assertEqual(quantize_snapshot({"overlap_bp": invalid}), {})
        self.assertEqual(quantize_bp(10**400), 10000)
        frames = track_s_history_to_frames([step(2*i) for i in range(16)], clean_projection=True)
        tensor = locus_features.extract_causal_locus_tensor(frames)
        for edge, expected in ((.15005, 8500), (.06505, 9350), (.02505, 9750)):
            tensor[-1, 0, locus_features.FEATURE_INDEX["near_occluder_edge"]] = edge
            offline = CausalPrefixView.from_tensor(tensor).front
            raw, _ = locus_features._bound_front_snapshot(tensor, 16)
            self.assertEqual(offline["edge_proximity_bp"], expected)
            self.assertEqual(quantize_snapshot(raw)["edge_proximity_bp"], expected)

    def test_one_van_cold_start_and_missing_derivatives(self):
        msg = step()
        front = {k: msg[k] for k in ("visible_front_tracks", "front_cues")}
        sampled = arms._front_window([(0, front)])
        self.assertEqual(len(track_s_history_to_frames(sampled)[-1].boxes), 2)
        frames = track_s_history_to_frames(sampled, clean_projection=True)
        self.assertEqual([len(f.boxes) for f in frames], [0] * 15 + [1])
        raw, sign = extract_bound_front_snapshot(frames, history_valid_count=1)
        self.assertEqual((raw["heavy"], sign), (1, 1))
        self.assertEqual(set(raw), {"heavy", "overlap_bp", "edge_proximity_bp"})
        self.assertTrue(0. < raw["overlap_bp"] < 1.)
        self.assertEqual(extract_bound_front_snapshot(frames, history_valid_count=16)[0].keys(),
                         raw.keys() | {"emerged"})
        self.assertEqual(extract_bound_front_snapshot(track_s_history_to_frames(
            [step(2*i, van=None) for i in range(16)], clean_projection=True)), ({}, 0))

    def test_bound_locus_avoids_actor_mixing_and_breaks_ties_canonically(self):
        winner = DetectionBox(.4, .25, .6, .85, "vehicle")
        old = DetectionBox(.7, .45, .8, .55, "heavy_occluder")
        expanding = replace(old, y1=.35, y2=.65)
        frames = [FrameDetections(i, (winner, old)) for i in range(15)]
        raw, sign = extract_bound_front_snapshot(frames + [FrameDetections(15, (expanding, winner))])
        self.assertEqual((raw["heavy"], sign, raw["expansion_milli"], raw["closing_milli"]),
                         (0, 0, 0., 0.))
        self.assertEqual((raw["overlap_bp"], raw["emerged"]), (1., 0))
        left = DetectionBox(.125, .25, .25, .75, "heavy_occluder")
        right = replace(left, x1=.75, x2=.875)
        for pair in ((left, right), (right, left)):
            snapshot, sign = extract_bound_front_snapshot([FrameDetections(i, pair) for i in range(16)])
            self.assertEqual((snapshot["heavy"], sign), (1, -1))

    def test_history_counts_sensor_slots_and_rejects_holds(self):
        weights = np.zeros_like(temporal_features(np.zeros((16, 6, 24))))
        temporal = B3ResidualModel(B3RuleSpec(), "temporal_residual", 1., 4., weights, 1., "dev")
        with patch.object(Path, "read_bytes", return_value=temporal.to_json().encode()):
            server = worker(prior_model_path="prior.json", require_full_history=True,
                            clean_projection=True, action_consistent=True)
        model = server.executor.model
        with patch.object(model, "score", wraps=model.score) as score, \
                patch.object(arms, "track_s_history_to_frames", wraps=track_s_history_to_frames) as project:
            for tick in range(30):
                row = drive(server, step(tick, van=25.))
                self.assertFalse(row["history_ready"] or row["trigger_activate"])
                self.assertEqual(row["u_selected"], row["u_base"])
            score.assert_not_called()
            ready = drive(server, step(30, van=25.))
            self.assertTrue(ready["history_ready"] and ready["trigger_activate"])
            self.assertEqual(ready["history_valid_count"], 16)
            score.assert_called_once()
            self.assertEqual(project.call_args.kwargs, {"clean_projection": True})
        server = worker(require_full_history=True)
        for i in range(17):
            if i != 8:
                row = drive(server, step(2*i, van=25.))
        self.assertEqual(row["history_valid_count"], 15)
        self.assertFalse(row["history_ready"] or row["trigger_activate"])


class AuthorityTests(unittest.TestCase):
    def setUp(self):
        self.prep = dict(mode="PREP", dv="ANY", lat="ANY", duration="ANY", gate="STANDARD")
        skip = dict(leaf=dict(mode="PASS"))
        right = dict(test=dict(feature="left_clear", ge=1), no=skip, yes=dict(leaf=self.prep))
        tree = dict(schema="hegel-tree/1", library_version="v2",
                    root=dict(test=dict(feature="heavy", ge=1), no=skip, yes=right))
        compiled = compile_tree(tree)
        digest = canonical_digest(dict(schema="hc-compiled-tree/1", tree_sha256=compiled.tree_sha256,
                                       library_version="v2", code=compiled.bytecode))
        self.assertEqual(digest, compiled.compiled_bytecode_digest)
        self.binding = dict(tree_sha256=compiled.tree_sha256, compiled_bytecode_digest=digest)
        self.uid = hashlib.sha256(f"hc-leaf-uid/1:{compiled.tree_sha256}:11".encode()).hexdigest()
        self.eligible = dict(eligible=True, n_families=4, n_towns=2)
        self.files = {"tree.json": json.dumps(tree).encode()}

    def reset(self, *, library_version="v2", **options):
        server = arms.UnifiedPolicyWorkerServer()
        config = dict(arm="HEGEL_TREE", tree_json_path="tree.json", library_version=library_version,
                      **asdict(CONFIG), **options)
        with patch.object(Path, "read_bytes", lambda path: self.files[path.name]):
            ack = server.handle(dict(cmd="reset", episode_id="tree", mode="contingency", config=config))
        for key, value in self.binding.items():
            self.assertEqual(ack[key], value)
        return server, ack

    def test_tagged_v2_tree_rejects_explicit_v1_at_reset(self):
        with self.assertRaisesRegex(ValueError, "conflicts with document tag"):
            self.reset(library_version="v1")

    def ready(self, **options):
        server, ack = self.reset(**options)
        for i in range(15):
            drive(server, step(2*i, van=25.))
        offer = server.handle(step(30, van=25.))
        final = server.handle(dict(cmd="feedback", applied=offer["u_selected"]))
        self.assertEqual(offer["guard_state"], final["guard_state"])
        for receipt in (offer, final):
            self.assertEqual((receipt["leaf_uid"], receipt["history_valid_count"]), (self.uid, 16))
            for key in (*self.binding, "authority_mode"):
                self.assertEqual(receipt[key], ack[key])
        return server.executor, final

    def test_unsupported_leaf_pass_and_explicit_discovery_probe(self):
        default, row = self.ready()
        self.assertEqual(row["authority_mode"], "CALIBRATED_GUARD")
        self.assertEqual((row["route_status"], row["guard_state"], row["trigger_reason"]),
                         ("UNSUPPORTED_LEAF_PASS", "INSUFFICIENT_SUPPORT", "unsupported_leaf"))
        self.assertEqual((row["mask"], row["trigger_activate"], row["selected_contract_id"]),
                         (0, False, None))
        self.assertEqual(row["u_selected"], row["u_base"])
        probe, row = self.ready(discover_prior_probe=True)
        self.assertEqual((row["authority_mode"], row["owner_leaf"]), ("DISCOVER_PRIOR_PROBE", "11"))
        self.assertTrue(row["trigger_activate"])
        seal = PolicySeal("S", "a"*40, tuple((name, "0"*64) for name in PARTS))
        self.assertNotEqual(default.bind_policy_seal(seal).digest(), probe.bind_policy_seal(seal).digest())

    def test_leaf_binding_counts_and_nearest_verified_ancestor(self):
        for key in self.binding:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "leaf support"):
                self.reset(leaf_support={**self.binding, key: "0"*64, "leaves": {"11": self.eligible}})
        for change in (dict(eligible=False), dict(eligible=1), dict(n_families=3), dict(n_towns=1)):
            bank = dict(self.binding, leaves={"11": dict(self.eligible, **change)})
            with self.subTest(change=change):
                _, row = self.ready(leaf_support=bank)
                self.assertEqual((row["mask"], row["guard_state"]), (0, "INSUFFICIENT_SUPPORT"))
        for key in (self.uid, "11"):
            _, row = self.ready(leaf_support=dict(self.binding, leaves={key: self.eligible}))
            self.assertEqual((row["authority_mode"], row["owner_leaf"]), ("CALIBRATED_GUARD", "11"))
        bank = dict(self.binding, leaves={}, ancestors={
            "": dict(self.eligible, action=self.prep),
            "1": dict(self.eligible, action=dict(self.prep, lat="ZERO"))})
        self.files["support.json"] = json.dumps(bank).encode()
        _, row = self.ready(leaf_support_path="support.json")
        self.assertEqual((row["node_path"], row["owner_leaf"], row["authority_path"]), ("11", "1", "1"))
        self.assertEqual(row["selected_contract_id"], "dv3/y0/full")

    def test_learned_residual_requires_explicit_ablation(self):
        with self.assertRaisesRegex(ValueError, "HEGEL_TREE disables learned linear residual by default"):
            self.reset(prior_model_path="prior.json")
        data = b'{"weights":{"speed_mps":-0.001}}'
        self.files["prior.json"] = data
        _, row = self.ready(prior_model_path="prior.json", allow_learned_residual=True)
        self.assertEqual(row["prior_sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(row["guard_state"], "INSUFFICIENT_SUPPORT")

    def test_action_consistency_cannot_change_comparator_identity(self):
        for arm in sorted(set(arms.ALL_ARMS.names) - {"G6", "HEGEL_TREE"}):
            with self.subTest(arm=arm), self.assertRaisesRegex(
                    ValueError, "action_consistent is only valid for G6 and HEGEL_TREE"):
                worker(arm, action_consistent=True)
        for arm in ("B1", "B1+", "B2", "B3"):
            self.assertEqual(drive(worker(arm), step())["trigger_reason"], "heuristic")
        self.assertEqual(drive(worker("B5"), step(van=25.))["trigger_reason"], "earliest_feasible")


class ExecutorTests(unittest.TestCase):
    def test_common_monitor_and_untouched_base(self):
        for speed, gap, expected in ((13., 23., False), (14., 8., False), (12.5, 23., False),
                                     (12.6, .2, True), (12., 23., True), (1., 28.1, False)):
            track = dict(kind="vehicle", speed_mps=speed, gap_m=gap, lateral_m=0.)
            obs = TrackSObservation.from_step(step(van=None, actor=track))
            self.assertEqual(arms._imminent_visible_threat(obs, None), expected)
        lead = dict(kind="vehicle", speed_mps=13., gap_m=23., lateral_m=0.)
        crossing = dict(kind="pedestrian", speed_mps=2.4, gap_m=15., lateral_m=2.4)
        base, monitor = worker("B0"), worker("B0_emg")
        for i, track in enumerate((lead, dict(lead, speed_mps=14.), crossing)):
            msg = step(i, van=None, actor=track)
            a, b = drive(base, msg), drive(monitor, msg)
            self.assertEqual(a["u_selected"], b["u_base"])
            if i < 2:
                self.assertEqual(a["u_applied"], b["u_applied"])
                self.assertEqual(a["controller_memory_digest"], b["controller_memory_digest"])
            else:
                self.assertEqual(a["u_applied"]["brake"], 0.)
                self.assertEqual(b["u_applied"]["brake"], 1.)
                self.assertEqual(b["arbitration_reason"], "visible_emergency")
        # An empty tree, incomplete history and tight rear cannot silence the monitor.
        row = drive(worker("HEGEL_TREE"), step(van=None, actor=crossing, rear=18.))
        self.assertTrue(row["emergency_active"])
        self.assertFalse(row["history_ready"] or row["trigger_activate"])
        self.assertEqual(row["u_selected"]["brake"], 1.)

    def test_arm_registry_and_forward_v2(self):
        for name in ("B0_emg", "HEGEL_TREE", "B3_fixture_rule", "Bsim_fixture", "Bretrieval_fixture"):
            self.assertIn(name, arms.ALL_ARMS)
        for alias, original in (("B3_fixture_rule", "B3"), ("Bsim_fixture", "Bsim"),
                                ("Bretrieval_fixture", "Bretrieval")):
            self.assertEqual(drive(worker(alias), step())["u_selected"],
                             drive(worker(original), step())["u_selected"])
        r = drive(worker("Bforward", library_version="v2", rear_mode=CONDITIONED), step(rear=18.))
        self.assertEqual(r["parity_checked"], 113)
        self.assertEqual(r["false_safe"] + r["false_unsafe"] + r["parity_unresolved"], [])

    def test_tree_adapter_uses_full_bank_and_retains_owner(self):
        # Control the routed request while exercising the real verifier and recovery.
        runtime, ownership = Mock(), Mock(can_start=True)
        runtime.quantize_snapshot.side_effect = lambda raw: {k: round(v) for k, v in raw.items()}
        runtime.route.return_value = SimpleNamespace(path="1", mask=1 << 19, gamma_b_bp=500,
                                                     gamma_d_bp=500, status="REQUEST")
        ownership.update.side_effect = lambda phase, path: None if phase == "BASE" else "1"
        root = dict(test=dict(feature="heavy", ge=1), no=dict(leaf=dict(mode="PASS")),
                    yes=dict(leaf=dict(mode="PREP", dv="FIRM", lat="AWAY", duration="FULL", gate="STANDARD")))
        compiled = compile_tree(dict(schema="hegel-tree/1", library_version="v2", root=root))
        tree = SimpleNamespace(runtime=runtime, ownership=ownership, file_sha256="b"*64,
                               compiled=compiled)
        with patch.object(arms, "_TreePolicy", return_value=tree):
            server = worker("HEGEL_TREE", tree_json_path="tree.json", discover_prior_probe=True,
                            library_version="v2")
        for i in range(16):
            row = drive(server, step(2*i, van=25.))
        self.assertEqual(row["tree_sha256"], compiled.tree_sha256)
        self.assertEqual((row["owner_leaf"], row["node_path"], row["route_status"]), ("1", "1", "REQUEST"))
        self.assertEqual(row["selected_contract_id"], GRID_V2[20].contract_id)
        raw = runtime.quantize_snapshot.call_args.args[0]
        self.assertNotIn("rear_ref_mm", raw)
        self.assertEqual((raw["left_clear"], raw["right_clear"]), (1, 1))
        self.assertAlmostEqual(raw["vop500_bp"], max(row["j_imm"], row["j_025"]) - row["j_050"])
        self.assertEqual(runtime.route.call_args.args[-1], 1)
        self.assertEqual(row["w_wait_full"], row["j_025"])
        ownership.can_start = False
        runtime.route.return_value = SimpleNamespace(path="0", mask=0, gamma_b_bp=0,
                                                     gamma_d_bp=0, status="PASS")
        later = drive(server, step(32, van=25.))
        self.assertEqual((later["owner_leaf"], later["node_path"]), ("1", "0"))
        self.assertEqual(later["selected_contract_id"], row["selected_contract_id"])
        for i in range(17, 21):
            later = drive(server, step(2*i, van=None))
            self.assertEqual(later["owner_leaf"], "1" if i < 20 else None)
        self.assertEqual(later["phase"], "BASE")
        self.assertEqual(ownership.update.call_args.args[0], "BASE")

    def test_unobserved_side_does_not_erase_waiting_options(self):
        unknown = dict(kind="vehicle", gap_m=2., speed_mps=12.)
        result = drive(worker(action_consistent=True), step(side=[unknown]))
        self.assertFalse(result["trigger_activate"])
        self.assertEqual(result["trigger_reason"], "SEARCH_UNRESOLVED")
        self.assertEqual(result["u_selected"], result["u_base"])

    def test_conditioned_rear_accounts_for_faster_distant_follower(self):
        msg = step(van=25., rear=18.)
        rear = [dict(kind="vehicle", gap_m=16., speed_mps=5.),
                dict(kind="vehicle", gap_m=19., speed_mps=21.)]
        msg = make_step(0, msg["ego"], msg["visible_front_tracks"], rear, [],
                        msg["route_waypoints_local"], msg["front_cues"])
        result = drive(worker("Bforward", rear_mode=CONDITIONED), msg)
        self.assertFalse(result["trigger_activate"])
        self.assertEqual(result["u_selected"], result["u_base"])
        self.assertEqual(result["false_safe"] + result["false_unsafe"], [])

    def test_v2_high_mask_bit_and_side_veto(self):
        scene = SceneGeometry(KinematicEnvelope(v0=10.), CorridorObstacle(33., 34., -.4, 3., 1.),
                              occluder=OccluderBox(20., 23., .65, 4.))
        bank = build_nested_delay_library(scene, GRID_V2)
        row = evaluate_action_consistent_trigger(bank, .75, mask=1 << 24)
        self.assertTrue(row.activate)
        self.assertEqual(row.contract_id, "dv0/y-0.4/early")
        # A tracking speed disturbance must not turn a pure shift into braking.
        prep = arms._Preparation(GRID_V2[25], 0, 10., 0., 0.)
        base = arms.Command(.2, 0., 0.)
        shifted = prep.command(TrackSObservation.from_step(step(10, speed=11.)), base, CONFIG)
        self.assertEqual((shifted.throttle, shifted.brake), (base.throttle, base.brake))
        self.assertLess(shifted.steer, base.steer)
        side = dict(kind="vehicle", gap_m=1., speed_mps=10., lateral_m=-2.5)
        obs = TrackSObservation.from_step(step(side=[side]))
        allowed = arms._side_filtered(bank, obs, ego=scene.ego)
        self.assertFalse(evaluate_action_consistent_trigger(allowed, .75, mask=1 << 24).activate)


if __name__ == "__main__":
    unittest.main()
