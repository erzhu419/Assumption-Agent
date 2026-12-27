"""Stationary-van decision and handback reconstructed from DEV-Criticality-v1 28/E and 28/N."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hegel_contingency import contingency_arms as arms, lattice, revision_verifier as rv
from hegel_contingency.contracts import Command
from hegel_contingency.guard import ManeuverPhase, RegularizedKnowledgeGuard, SupportRegion
from hegel_contingency.ipc_protocol import make_step
from hegel_contingency.track_s import TrackSConfig, TrackSObservation

import test_ctrl01_v42_revision_and_handoff as fixtures


# Rounded 28/N diagnostic values. Invert the tree's +686 mm stop margin
# using the matrix runner's F08 braking and actuator delay assumptions.
CONFIG = TrackSConfig(ego_brake_mps2=6., ego_delay_s=.3, follower_brake_mps2=5., follower_delay_s=1.3)
GAP = .686 + 13.643 * CONFIG.ego_delay_s + 13.643**2 / (2. * CONFIG.ego_brake_mps2)
TICK_NS = 50_000_000
BASE = Command(.7, 0., 0.)


def _observation(tick, gap, speed=13.643, accel=-.614, y=0.):
    # Idealized straight lane and box geometry, with no emerging actor.
    ego = dict(speed_mps=speed, accel_mps2=accel, yaw_rad=0., lateral_offset_m=y,
               speed_limit_mps=15., curvature_inv_m=0., red_light_stop_dist_m=None,
               geometry_valid=True, lane_width_m=3.5, left_boundary_m=-1.75, right_boundary_m=1.75,
               relative_heading_rad=0., ego_half_length_m=2.4, ego_half_width_m=1.,
               ego_box_offset_x_m=0., ego_box_offset_y_m=0., ego_box_yaw_rad=0.)
    front = []
    if gap >= 0.:
        front.append(dict(kind="occluder", gap_m=gap, lateral_m=3.2 - y, speed_mps=0.))
    return TrackSObservation.from_step(make_step(tick*TICK_NS, ego, front, [], [], [[10., 0.]], []))


def _executor(*, handoff=False, first_tick=78):
    early = dict(mode="PREP", dv="FIRM", lat="ZERO", duration="EARLY", gate="STANDARD")
    root = dict(test=dict(feature="expansion_milli", ge=500), no=dict(leaf=early),
                yes=dict(leaf=dict(early, lat="AWAY", duration="FULL")))
    with TemporaryDirectory() as directory:
        tree = Path(directory) / "tree.json"
        tree.write_text(json.dumps(dict(schema="hegel-tree/1", library_version="v3", root=root)))
        executor = arms.UnifiedContingencyExecutor(
            "HEGEL_TREE", CONFIG, tree_json_path=tree, library_version="v3", discover_prior_probe=True,
            lane_verifier_version="actual_v1", monitor_version="predictive_v1", wait_mode="masked_wait",
            enable_owned_revision=True, enable_protective_handoff=handoff, revision_yield_bank=True)
    executor.machine.phase = ManeuverPhase.COMMITTED
    executor.owner_leaf = executor.tree.ownership.update("COMMITTED", "0")
    contract = next(q for q in lattice.GRID_V3 if q.contract_id == "dv2/y0/early")
    executor.preparation = arms._Preparation(contract, 58*TICK_NS, 14.608, .251, 0.,
                                             braking_ns=63*TICK_NS if first_tick > 63 else None,
                                             override_s=1.6, handback_s=3.768)
    for tick in range(first_tick - 30, first_tick):
        gap = GAP + .7*(78-tick) if first_tick == 78 else 34.696 + .73*(58-tick)
        executor._record_front(_observation(tick, gap))
    return executor


def _step(executor, obs):
    receipt = executor.evaluate(obs, BASE)
    executor.advance(receipt.u_applied)
    return receipt


def _scene(obs):
    return arms.observation_to_scene_geometry(obs, CONFIG, lane_verifier_version="actual_v1")


def _v42b_executor(*, handoff=False):
    """Replay the admitted V4.2b overlay even if a newer bank selects a different target."""
    executor = _executor(handoff=handoff)
    overlay = rv.RevisionOverlay(78*TICK_NS, 1.7, 4., -.15, "dv6/y-0.15/yield", "1",
                                 horizon_s=2.7, override_s=2.5)
    prep = replace(executor.preparation, revision=overlay)
    profile = rv.combined_profile(_scene(_observation(78, GAP)), prep, 1.)
    handback = 2.5 + profile.v(1.5) / CONFIG.ego_brake_mps2
    executor.preparation = replace(prep, revision=replace(overlay, handback_s=handback), handback_s=handback)
    executor.owner_leaf = executor.tree.ownership.revise("1", max_revisions=1)
    return executor


class TestStationaryVanWitness(unittest.TestCase):
    def _revise(self, *, handoff=False):
        executor = _executor(handoff=handoff)
        executor.enable_v42_telemetry()
        obs = _observation(78, GAP)
        self.assertEqual(_step(executor, obs).arbitration_reason, "preventive_braking")
        self.assertEqual(executor.machine.phase, ManeuverPhase.COMMITTED)
        decision = executor._revision_decision
        self.assertTrue(decision.activate)
        self.assertAlmostEqual(decision.keep_eval.switch_s, 1.5)
        self.assertAlmostEqual(decision.keep_eval.front_margin, -8.90, delta=.01)
        self.assertAlmostEqual(decision.best_eval.switch_s, 1.5)
        self.assertAlmostEqual(decision.best_eval.front_margin, 2.430, delta=.001)
        scene = _scene(obs)
        for row in (decision.keep_eval, *decision.evaluations):
            if row.reason in ("front", "verified"):
                self.assertEqual(row.switch_s, row.reveal_time + scene.ego.sigma + scene.ego.rho)
            if row.overlay is not None:
                self.assertEqual(row.overlay.override_s, 1. + row.switch_s)
        self.assertEqual(executor.tree.ownership.revision_history, ("0", "1"))
        prep = executor.preparation
        self.assertEqual(prep.revision.target_contract_id, "dv6.5/y-0.15/yield")
        self.assertEqual(prep.revision.continuation_mode, "STOP")
        self.assertAlmostEqual(prep.override_s, 1.6)
        self.assertAlmostEqual(prep.revision.override_s, 2.5)
        self.assertAlmostEqual(prep.revision.horizon_s, 2.7)
        profile = rv.combined_profile(scene, prep, 1.)
        self.assertAlmostEqual(prep.handback_s, 1. + 1.5 + profile.v(1.5)/CONFIG.ego_brake_mps2)
        return executor, profile

    def test_28_e_unrevised_clock_survives_until_node_one_enters_support(self):
        # P0-01. Replay rounded speed, acceleration and stop margin in mm
        # from the pre-emergence 28/E trace, starting with the admitted owner.
        measurements = (
            (14.608, .251, 12531), (14.593, -.301, 11842), (14.605, .253, 11077),
            (14.590, -.302, 10388), (14.599, .171, 9635), (14.573, -.524, 8977),
            (14.564, -.161, 8269), (14.521, -.865, 7657), (14.496, -.513, 6997),
            (14.434, -1.227, 6435), (14.392, -.841, 5822), (14.314, -1.556, 5306),
            (14.259, -1.100, 4731), (14.168, -1.820, 4253), (14.106, -1.239, 3701),
            (14.005, -2.020, 3253), (13.945, -1.207, 2702), (13.836, -2.177, 2280),
            (13.787, -.976, 1705), (13.673, -2.277, 1301), (13.643, -.614, 686),
        )
        executor = _executor(first_tick=58)
        executor.enable_v42_telemetry()
        # A one-dimensional support fixture reproduces the observed leaf
        # transitions. Expansion reaches 500 at tick 67, support opens at 78.
        executor._leaf_guards = {
            path: RegularizedKnowledgeGuard(("stop_margin_mm",), (
                SupportRegion(("tree",), (0.,), path, 4, .2, ((radius**2,),)),))
            for path, radius in (("0", 20000.), ("1", 1000.))}
        for tick, (speed, accel, mm) in enumerate(measurements, 58):
            gap = mm/1000. + speed*CONFIG.ego_delay_s + speed**2/(2.*CONFIG.ego_brake_mps2)
            obs = _observation(tick, gap, speed, accel)
            elapsed = (tick-58)*.05
            motion, _, (margin, _, _) = rv._owned_motion(_scene(obs), executor.preparation, elapsed, True, ())
            self.assertAlmostEqual(motion.switch, 1.6 - elapsed, msg=tick)
            self.assertGreater(margin, 0., tick)
            _step(executor, obs)
            self.assertEqual(executor.node_path, "0" if tick < 67 else "1", tick)
            self.assertEqual(executor.route_status, "UNSUPPORTED_LEAF_PASS" if 67 <= tick < 78 else "REQUEST")
            self.assertEqual(executor.machine.phase, ManeuverPhase.COMMITTED, tick)
            self.assertTrue(executor.last_v42_telemetry["physical_checks"]["front_ok"], tick)
            self.assertEqual(executor.preparation.contract.contract_id, "dv2/y0/early")
            self.assertEqual(executor.revision_applied, tick == 78, tick)
        self.assertEqual(executor.tree.ownership.revision_history, ("0", "1"))
        self.assertEqual(executor.preparation.revision.target_contract_id, "dv6.5/y-0.15/yield")
        self.assertLess(executor._revision_decision.keep_eval.front_margin, 0.)

    def test_28_n_stationary_van_keeps_the_admitted_switch_through_emergence(self):
        for handoff in (False, True):
            with self.subTest(handoff=handoff):
                self._unbraked_replay(handoff, veto_tick=109)

    def test_28_n_unbraked_tick_110_and_instantaneous_acceleration_envelope(self):
        # With instantaneous quintic acceleration the upper delay bound
        # already runs out at 108, even though the FIFO alone still clears.
        self._unbraked_replay(False, veto_tick=108, delayed=False)
        # Reconstruct tick 110 independently of the veto at 109.
        self._unbraked_replay(False, veto_tick=110)

    def _unbraked_replay(self, handoff, veto_tick, delayed=True):
        executor, profile = self._revise(handoff=handoff)
        revision = executor.preparation.revision
        # Keep the ideal positions and speeds. For the delayed actuator,
        # acceleration is the next applied FIFO slot once the queue fills.
        for tick in range(79, veto_tick + 1):
            t = (tick - 78) * .05
            queue = executor._queued_accels
            a = queue[0] if delayed and len(queue) == queue.maxlen else profile.a_long(t)
            obs = _observation(tick, GAP - profile.x(t), profile.v(t), a, profile.y(t))
            scene = _scene(obs)
            self.assertIsNotNone(scene.occluder)
            self.assertEqual(executor.preparation.stop_due(obs, CONFIG), tick >= 101)
            motion, reveal, (margin, _, _) = rv._owned_motion(scene, executor.preparation, 1. + t, True, ())
            self.assertAlmostEqual(motion.switch, max(0., (108 - tick) * .05), msg=tick)
            self.assertGreater(margin, 0., tick)
            if tick == 81:
                self.assertAlmostEqual(rv._causal_switch(scene, reveal), 1.5)
                self.assertAlmostEqual(margin, 2.430, delta=.001)
            if tick == 101 or tick >= 108:
                command = executor.preparation.command(obs, BASE, CONFIG)
                target = arms._command_accel(command, CONFIG)
                fast, slow = executor._v42_delay_bounds(obs)
                options = dict(horizon=7., include_hidden=True, stop_only=True)
                fifo, = executor._executable_front_margins(obs, scene, (target,), fast, fast, **options)
                self.assertAlmostEqual(fifo, {101: 3.823, 108: .449, 109: -.157, 110: -.775}[tick], places=3)
                if not delayed and tick == 108:
                    bound, = executor._executable_front_margins(obs, scene, (target,), fast, slow, **options)
                    self.assertAlmostEqual(bound, -.243, places=3)
                if tick == 109 and veto_tick == 110:
                    # Feed the rejected quintic command into both queues
                    # to reproduce the second audited counterfactual.
                    executor._v42_pending_accels.append(target)
                    executor.advance(command)
                    continue
            previous_accel = arms._command_accel(executor.last_applied, CONFIG)
            receipt = _step(executor, obs)
            self.assertEqual(receipt.guard_state, "ACTIVE", tick)
            self.assertEqual(executor._physical_checks["front_ok"], tick < veto_tick)
            if tick == veto_tick:
                if handoff:
                    self.assertTrue(executor._physical_checks["rear_ok"])
                    self.assertEqual(executor.protective_handoff_mode, "BOUNDED_DECEL")
                    self.assertIsNotNone(executor.preparation.protective_decel_mps2)
                    self.assertEqual(executor.machine.phase, ManeuverPhase.COMMITTED)
                else:
                    self.assertEqual(receipt.arbitration_reason, "physical_veto")
                    self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
                    self.assertIsNone(executor.preparation)
                break
            self.assertEqual(receipt.arbitration_reason, "preventive_braking", tick)
            self.assertEqual(executor.machine.phase, ManeuverPhase.COMMITTED, tick)
            self.assertEqual(executor.preparation.revision, revision)
            accel = arms._command_accel(receipt.u_applied, CONFIG)
            self.assertTrue(-scene.ego.max_decel < accel < 0., tick)
            self.assertLessEqual(abs(accel - previous_accel), scene.ego.j_max * .05, tick)
            self.assertLess(profile.v(t), profile.v(t - .05))

    def test_28_n_visible_secondary_still_vetoes_at_tick_81(self):
        executor = _v42b_executor()
        prep = executor.preparation
        profile = rv.combined_profile(_scene(_observation(78, GAP)), prep, 1.)
        t = .15
        scene = _scene(_observation(81, GAP - profile.x(t), profile.v(t), profile.a_long(t), profile.y(t)))
        # Put a visible track in the lane at the same longitudinal position.
        # Stopping at 1.35 s would clear both, but this track requires 1.50 s.
        extra = replace(scene.obstacle, y_lo=-.4, y_hi=.4, v_y=0.)
        self.assertIs(rv.revised_front_contact(scene, prep, 1.15, conditional_recovery=True), False)
        for only in (False, True):
            motion, reveal, (margin, _, _) = rv._owned_motion(scene, prep, 1.15, True, (extra,), extras_only=only)
            self.assertAlmostEqual(motion.switch, 1.5 if only else 1.35)
            self.assertAlmostEqual(rv._causal_switch(scene, reveal), 1.5)
            self.assertAlmostEqual(margin, -.0254, delta=.0001)
            self.assertIs(rv.revised_front_contact(scene, prep, 1.15, conditional_recovery=True,
                                                   extra_front_obstacles=(extra,), extras_only=only), True)

    def test_28_n_visible_second_van_uses_causal_switch_at_tick_81(self):
        # P0-04. Reproduce the audited dv6 trajectory and also exercise the
        # stronger current target with a closer solid inside its stopping path.
        for audited, gap, expected in ((True, 24.2, -.586684), (False, 23.2, -.408703)):
            with self.subTest(gap=gap):
                executor = _v42b_executor() if audited else _executor()
                executor.enable_v42_telemetry()
                initial = _observation(78, GAP)
                _step(executor, initial)
                prep = executor.preparation
                profile = rv.combined_profile(_scene(initial), prep, 1.)
                for tick in (79, 80, 81):
                    t = (tick - 78) * .05
                    obs = _observation(tick, GAP - profile.x(t), profile.v(t), profile.a_long(t), profile.y(t))
                    if tick < 81:
                        _step(executor, obs)
                self.assertIs(rv.revised_front_contact(_scene(obs), prep, 1.15, conditional_recovery=True), False)
                solid = dict(kind="occluder", gap_m=gap, lateral_m=2.6, speed_mps=0.)
                obs = replace(obs, visible_front_tracks=(*obs.visible_front_tracks, solid))
                scene = _scene(obs)
                self.assertEqual(len(scene.solids), 2)
                motion, reveal, (margin, _, _) = rv._owned_motion(scene, prep, 1.15, True, ())
                self.assertAlmostEqual(motion.switch, 1.35)
                self.assertAlmostEqual(rv._causal_switch(scene, reveal), 1.5)
                self.assertAlmostEqual(margin, expected, places=6)
                self.assertIs(rv.revised_front_contact(scene, prep, 1.15, conditional_recovery=True), True)
                _step(executor, obs)
                self.assertFalse(executor.last_v42_telemetry["physical_checks"]["front_ok"])
                self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)

    def test_28_n_visible_primary_uses_its_own_response_at_tick_108(self):
        executor, profile = self._revise()
        prep = executor.preparation
        t = 1.5
        scene = _scene(_observation(108, GAP - profile.x(t), profile.v(t), profile.a_long(t), profile.y(t)))
        visible = replace(scene, occluder=None, extra_solids=scene.solids,
                          obstacle=replace(scene.obstacle, y_lo=-.4, y_hi=.4, v_y=0.))
        motion, _, (margin, _, _) = rv._owned_motion(visible, prep, 2.5, True, ())
        self.assertAlmostEqual(motion.switch, CONFIG.ego_delay_s)
        self.assertLess(margin, 0.)
        self.assertIs(rv.revised_front_contact(visible, prep, 2.5, conditional_recovery=True), True)

    def test_earlier_routed_stop_blocks_keep_admission_and_retention(self):
        for dropped, first in ((False, 11), (True, 11), (True, 15)):
            with self.subTest(dropped=dropped, elapsed=first * .05):
                with TemporaryDirectory() as directory:
                    cfg = fixtures._config(directory, lane_verifier_version="actual_v1",
                                           enable_owned_revision=True, enable_protective_handoff=True)
                    cfg.update(ego_brake_mps2=8., ego_delay_s=.2)
                    executor = arms.UnifiedContingencyExecutor.from_reset_config(cfg)
                executor.machine.phase = ManeuverPhase.COMMITTED
                executor.owner_leaf = executor.tree.ownership.update("COMMITTED", "0")
                executor.preparation = arms._Preparation(lattice.GRID_V2[26], 29*TICK_NS, 13., 0., 0., override_s=1.4)
                # At elapsed .50 the visible pedestrian invalidates KEEP.
                # A normally routed revision earns an earlier .70 s STOP.
                actor = dict(kind="pedestrian", gap_m=13.263, lateral_m=0., speed_mps=0.)
                for tick in range(9, 40):
                    obs = replace(_observation(tick, -1., 13., 0.), visible_front_tracks=(actor,))
                    if tick < 39:
                        executor._record_front(obs)
                receipt = executor.evaluate(obs, Command(0., 0., 1.))
                executor.advance(receipt.u_applied)
                prep = executor.preparation
                self.assertTrue(executor.revision_applied)
                self.assertEqual(executor.route_status, "REQUEST")
                self.assertEqual((prep.override_s, prep.revision.override_s), (1.4, .7))
                self.assertTrue(prep.stop_due(obs, executor.config))
                self.assertTrue(prep.stop_due(_observation(38, 30.), executor.config))
                self.assertFalse(prep.stop_due(_observation(37, 30.), executor.config))
                # Independently replay a KEEP already admitted by Round 2.
                if dropped:
                    executor.preparation = replace(prep, lateral_dropped=True)
                side = dict(kind="vehicle", gap_m=1., speed_mps=13., lateral_m=-2.)
                for tick in range(first, 16):
                    obs = _observation(29 + tick, 30., 13., 0.)
                    obs = replace(obs, visible_side_tracks=(side,))
                    receipt = executor.evaluate(obs, Command(0., 0., 0.))
                    if dropped and tick == first:
                        self.assertFalse(executor._physical_checks["front_ok"])
                    self.assertNotEqual(executor.protective_handoff_mode, "KEEP_LONGITUDINAL")
                    self.assertIsNone(executor.preparation)
                    executor.advance(receipt.u_applied)

    def test_28_n_verified_stop_trajectory_hands_back_when_the_van_clears(self):
        executor, profile = self._revise()
        # Queue the verified STOP six ticks before its observed onset.
        # Feeding throttle while reporting full braking would leave the
        # actuator with a different suffix from the one under test.
        stop = rv._Motion(profile, executor._revision_decision.best_eval.switch_s, CONFIG.ego_brake_mps2)
        for tick in range(79, 120):
            t = (tick - 78) * .05
            accel = profile.a_long(t) if t <= stop.switch else -stop.brake
            obs = _observation(tick, GAP - stop.x(t), float(stop.v(t)), accel, profile.y(min(t, stop.switch)))
            base = Command(0., 0., 1.) if 102 <= tick < 116 else BASE
            receipt = executor.evaluate(obs, base)
            executor.advance(receipt.u_applied)
            if 102 <= tick < 116:
                self.assertEqual(receipt.u_applied.brake, 1.)
            self.assertEqual(receipt.guard_state, "ACTIVE" if tick < 116 else "OUT", tick)
            if tick < 116:
                self.assertEqual(executor.machine.phase, ManeuverPhase.COMMITTED, tick)
                self.assertEqual(receipt.arbitration_reason, "preventive_braking", tick)
            elif tick < 119:
                self.assertEqual(executor.machine.phase, ManeuverPhase.RECOVERING, tick)
                self.assertEqual(receipt.arbitration_reason, "recovery_handoff", tick)
                self.assertIsNone(executor.preparation)
            else:
                self.assertEqual(executor.machine.phase, ManeuverPhase.BASE)
                self.assertEqual(receipt.u_selected, BASE)
                self.assertTrue(executor.tree.ownership.can_start)
