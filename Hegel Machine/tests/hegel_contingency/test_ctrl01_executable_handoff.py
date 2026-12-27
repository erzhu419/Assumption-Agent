"""CTRL-01 regressions for actuator commands and sensor freshness."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from hegel_contingency import contingency_arms as arms, lattice
from hegel_contingency.contracts import Command
from hegel_contingency.guard import ManeuverPhase
from hegel_contingency.ipc_protocol import make_step
from hegel_contingency.track_s import TrackSPlanner


def _observation(tick, *, blocked=False, rears=(), stale=None, front=(30., 4.),
                 kind="vehicle", waypoints=()):
    ego = dict(speed_mps=13., accel_mps2=0., yaw_rad=0., lateral_offset_m=0.,
               speed_limit_mps=13., curvature_inv_m=0., red_light_stop_dist_m=None,
               lane_width_m=3.6, left_boundary_m=-1.8, right_boundary_m=1.8,
               relative_heading_rad=0., ego_half_length_m=2.25, ego_half_width_m=.9,
               ego_box_offset_x_m=0., ego_box_offset_y_m=0., ego_box_yaw_rad=0., geometry_valid=True)
    lead = dict(kind=kind, gap_m=front[0], lateral_m=front[1], speed_mps=0.)
    rear = [dict(kind="vehicle", gap_m=gap, speed_mps=v) for gap, v in rears]
    side = [dict(kind="vehicle", gap_m=2., speed_mps=13., lateral_m=2.)] if blocked else []
    step = make_step(tick * 50_000_000, ego, [lead], rear, side, list(waypoints), [])
    obs = arms.TrackSObservation.from_step(step)
    packets = tuple(replace(p, capture_ns=obs.decision_ns - 50_000_000) if p.sensor == stale else p
                    for p in obs.packets)
    return replace(obs, packets=packets)


def _executor(*, revision=False, handoff=True, monitor="predictive_v1", delay=.2):
    executor = arms.UnifiedContingencyExecutor(
        "B5", arms.TrackSConfig(ego_delay_s=delay), monitor_version=monitor, lane_verifier_version="actual_v1",
        enable_owned_revision=revision, enable_protective_handoff=handoff)
    executor.enable_v42_telemetry()
    executor.machine.phase = ManeuverPhase.COMMITTED
    executor.preparation = arms._Preparation(
        lattice.GRID[17], 0, 13., 0., 0., braking_ns=100_000_000, continuation_mode="YIELD_RELEASE")
    return executor


def _shifted_stop(deadline, *, revised):
    # C01 owns the shift from the start. C11 adds it to the same dv2 brake.
    overlay = (arms.RevisionOverlay(250_000_000, 2.25, 0., .4, "dv2/y0.4/full", "1",
                                    override_s=deadline) if revised else None)
    return arms._Preparation(lattice.GRID[16 if revised else 18], 0, 13., 0., 0.,
                             override_s=deadline, revision=overlay)


class TestExecutableHandoff(unittest.TestCase):
    def test_queued_braking_prevents_far_face_escape(self):
        obs = _observation(15, blocked=True, kind="occluder", front=(.6, 3.4))
        scene = arms.observation_to_scene_geometry(obs, lane_verifier_version="actual_v1")
        brake = Command(0., 0., 1.)
        # Also check before the deadline so the clock alone cannot veto KEEP.
        for override in (.95, 1., 1.05):
            with self.subTest(override=override):
                executor = _executor()
                prep = arms._Preparation(lattice.GRID[18], 0, 13., 0., 0., override_s=override)
                executor.preparation = prep
                self.assertTrue(executor._executable_stop_clear(obs, scene, brake))
                for _ in range(4):
                    executor.advance(brake)
                self.assertFalse(executor._executable_stop_clear(obs, scene, brake))
                for rear_ok in (True, False):
                    self.assertIsNone(executor._protective_handoff(
                        obs, brake, scene, prep, front_ok=True, rear_ok=rear_ok, side_ok=False, lane_ok=True))
                executor.evaluate(obs, brake)
                self.assertEqual(executor.protective_handoff_mode, "PHYSICAL_FALLBACK")
                self.assertAlmostEqual(executor.monitor_record["front_margin_m"], -1.9375)
                self.assertIsNone(executor.preparation)

    def test_bounded_decel_cannot_stop_in_a_crossing_after_three_seconds(self):
        obs = _observation(15, blocked=True, kind="occluder", front=(4., 5.))
        scene = arms.observation_to_scene_geometry(obs, lane_verifier_version="actual_v1")
        executor = _executor()
        executor.preparation = arms._Preparation(lattice.GRID[18], 0, 13., 0., 0., override_s=1.5)
        stop = arms._monitor_motion(obs, executor.config, -8.)
        old, = arms._monitor_front_margins(obs, None, scene, [stop], v42_geometry=True, horizon=3.)
        self.assertEqual(old, float("inf"))
        receipt = executor.evaluate(obs, Command(0., 0., 1.))
        self.assertEqual(executor.protective_handoff_mode, "PHYSICAL_FALLBACK")
        self.assertEqual(receipt.u_selected.brake, 1.)
        self.assertAlmostEqual(executor.monitor_record["front_margin_m"], -2.7375)
        self.assertTrue(executor.monitor_record["unresolved_conflict"])

    def test_keep_expires_at_absolute_stop_deadline_even_with_distant_van(self):
        base = Command(0., 0., 0.)
        for revision in (False, True):
            for first in (13, 14, 15):
                with self.subTest(revision=revision, first=first):
                    executor = _executor(revision=revision)
                    executor.preparation = _shifted_stop(.95, revised=revision)
                    # The tick at .70 reaches .95 after the FIFO and command.
                    if first == 13:
                        receipt = executor.evaluate(_observation(13, blocked=True, kind="occluder",
                                                                 front=(30., 2.4)), base)
                        self.assertEqual(executor.protective_handoff_mode, "KEEP_LONGITUDINAL")
                        executor.advance(receipt.u_applied)
                    obs = _observation(max(14, first), blocked=True, kind="occluder", front=(30., 2.4))
                    executor.evaluate(obs, base)
                    self.assertNotEqual(executor.protective_handoff_mode, "KEEP_LONGITUDINAL")
                    self.assertIsNone(executor.preparation)

    def test_keep_cannot_stop_in_the_path_of_a_late_crossing(self):
        # The modeled pedestrian enters after the 3 s moving monitor ends.
        # The stopped vehicle would still occupy the crossing at that time.
        obs = _observation(15, blocked=True, kind="occluder", front=(6.9, 5.))
        executor = _executor()
        executor.preparation = arms._Preparation(lattice.GRID[18], 0, 13., 0., 0.,
                                                 override_s=1.5, lateral_dropped=True)
        self.assertFalse(executor.preparation.stop_due(obs, executor.config))
        receipt = executor.evaluate(obs, Command(0., 0., 0.))
        self.assertFalse(executor._physical_checks["front_ok"])
        self.assertEqual(executor.protective_handoff_mode, "BOUNDED_DECEL")
        self.assertEqual(executor.preparation.protective_decel_mps2, -5.)
        self.assertEqual(receipt.u_selected, Command(0., 0., 5./8.))

    def test_stop_sweeps_past_three_seconds_even_without_a_front_locus(self):
        # After 250 ms coasting and 2.75 s braking the ego has moved
        # 47.75 m. The box is beyond that point but inside the 48.75 m stop.
        obs = _observation(15, kind="occluder", front=(48.4, 2.2))
        obs = replace(obs, ego=dict(obs.ego, speed_mps=26., ego_half_width_m=1.25))
        executor = _executor()
        self.assertIsNone(arms.observation_to_scene_geometry(obs, executor.config))
        self.assertFalse(executor._executable_stop_clear(obs, None, Command(0., 0., 0.)))
        self.assertTrue(executor._executable_stop_clear(obs, None, Command(0., 0., 1.)))

    def test_stop_deadline_requires_clearance_after_one_executable_tick(self):
        obs = _observation(15, blocked=True, kind="occluder", front=(6.9, 2.4))
        base = Command(0., 0., 0.)
        for override in (.95, .75):
            with self.subTest(override=override):
                executor = _executor()
                prep = arms._Preparation(lattice.GRID[18], 0, 13., 0., 0., override_s=override)
                executor.preparation = prep
                scene = arms.observation_to_scene_geometry(obs, executor.config, lane_verifier_version="actual_v1")
                straight = replace(prep, lateral_dropped=True)
                bank = arms.evaluate_owned_revision_bank(
                    scene, straight, .75, (), leaf_path="", prior=.8, conditional_recovery=True)
                # Neither deadline can supply emergency braking before reveal.
                self.assertAlmostEqual(bank.keep_eval.switch_s, 1.15)
                self.assertAlmostEqual(bank.keep_eval.front_margin, -3.1000552272475126)
                command = straight.command(obs, base, executor.config)
                accel = arms._command_accel(command, executor.config)
                self.assertAlmostEqual(accel, -1.407702368)
                # With 200 ms already in flight, even full braking next tick is too late.
                motions = [arms._monitor_motion(obs, executor.config, -8., ramp) for ramp in ((accel,), ())]
                delayed, immediate = arms._monitor_front_margins(
                    obs, None, scene, motions, config=executor.config, v42_geometry=True)
                self.assertAlmostEqual(delayed, -.3966741836957599)
                self.assertAlmostEqual(immediate, .1375)
                self.assertFalse(executor._executable_stop_clear(obs, scene, command))
                # Compare against the same FIFO before evaluate enqueues
                # the newly selected tick.
                coast, bounded = executor._executable_front_margins(
                    obs, scene, (0., -5.), (), (), horizon=5., include_hidden=True, stop_only=True)
                receipt = executor.evaluate(obs, base)
                # KEEP is still vetoed. The protective command strictly
                # improves the stop without claiming the crossing is clear.
                self.assertFalse(executor._physical_checks["front_ok"])
                self.assertEqual(executor.protective_handoff_mode, "BOUNDED_DECEL")
                self.assertEqual(executor.preparation.speed_floor_mps, 11.)
                self.assertEqual(receipt.u_selected, Command(0., 0., 5./8.))
                self.assertLess(coast, delayed)
                self.assertLess(delayed, bounded)
                self.assertLess(bounded, 0.)
                self.assertFalse(executor.monitor_record["override_applied"])

    def test_stop_is_rechecked_on_the_next_owned_tick(self):
        base = Command(0., 0., 0.)
        for revision, handoff in ((True, False), (False, True), (True, True)):
            with self.subTest(revision=revision, handoff=handoff):
                executor = _executor(revision=revision, handoff=handoff)
                # C10 owns the straight contract directly. C01 and C11 first earn a safe KEEP.
                executor.preparation = (_shifted_stop(1.5, revised=revision) if handoff else
                                        arms._Preparation(lattice.GRID[16], 0, 13., 0., 0., override_s=1.5))
                # The parked vehicle intersects only the shifted corridor.
                first = executor.evaluate(_observation(14, blocked=True, front=(30., 2.25)), base)
                self.assertEqual(executor.machine.phase, ManeuverPhase.COMMITTED)
                if handoff:
                    self.assertEqual(executor.protective_handoff_mode, "KEEP_LONGITUDINAL")
                executor.advance(first.u_applied)
                # The suffix clears this late crossing. A stop after one
                # executable tick would leave the car inside the crossing.
                obs = _observation(15, kind="occluder", front=(4., 5.))
                prep = executor.preparation
                scene = arms.observation_to_scene_geometry(obs, executor.config, lane_verifier_version="actual_v1")
                command = prep.command(obs, base, executor.config)
                self.assertFalse(prep.stop_due(obs, executor.config))
                self.assertTrue(executor._front_solid_check(obs, scene, prep))
                self.assertFalse(executor._executable_stop_clear(obs, scene, command))
                self.assertTrue(executor._executable_stop_clear(obs, scene, command, include_hidden=False))
                receipt = executor.evaluate(obs, base)
                self.assertIs(executor.last_v42_telemetry["physical_checks"]["front_ok"], not handoff)
                if handoff:
                    self.assertIsNone(executor.preparation)
                    self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
                    self.assertEqual(receipt.u_selected, base)
                else:
                    self.assertEqual(executor.preparation, prep)
                    self.assertEqual(executor.machine.phase, ManeuverPhase.COMMITTED)
                    self.assertEqual(receipt.u_selected, command)
                self.assertFalse(executor.monitor_record["override_applied"])

    def test_visible_track_still_vetoes_an_owned_stop(self):
        base = Command(0., 0., 0.)
        for revision, handoff in ((True, False), (False, True), (True, True)):
            with self.subTest(revision=revision, handoff=handoff):
                executor = _executor(revision=revision, handoff=handoff)
                if revision:
                    overlay = arms.RevisionOverlay(250_000_000, 2.25, 1., 0., "dv2/y0/full", "1", override_s=.95)
                    prep = arms._Preparation(lattice.GRID[10], 0, 13., 0., 0., override_s=.95, revision=overlay)
                else:
                    # C01 is holding a previously accepted KEEP with time left on its clock.
                    prep = arms._Preparation(lattice.GRID[18], 0, 13., 0., 0., override_s=1.5, lateral_dropped=True)
                executor.preparation = prep
                first = executor.evaluate(_observation(14), base)
                executor.advance(first.u_applied)
                obs = _observation(15, kind="pedestrian", front=(13.4, 0.))
                scene = arms.observation_to_scene_geometry(obs, executor.config, lane_verifier_version="actual_v1")
                self.assertTrue(executor._front_solid_check(obs, scene, prep))
                command = prep.command(obs, base, executor.config)
                self.assertFalse(executor._executable_stop_clear(obs, scene, command, include_hidden=False))
                receipt = executor.evaluate(obs, base)
                self.assertFalse(executor.last_v42_telemetry["physical_checks"]["front_ok"])
                self.assertIsNone(executor.preparation)
                self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
                self.assertEqual(receipt.u_selected.brake, 1.)
                self.assertTrue(executor.monitor_record["override_applied"])

    def test_keep_accounts_for_queued_throttle_and_a_secondary_front_track(self):
        obs = _observation(15, blocked=True, front=(11., 2.25))
        secondary = dict(kind="pedestrian", gap_m=14.2, speed_mps=0., lateral_m=0.)
        obs = replace(obs, visible_front_tracks=(*obs.visible_front_tracks, secondary))
        for throttle in (0., 1.):
            with self.subTest(throttle=throttle):
                executor = _executor()
                # Keep the deadline beyond this tick so only the queued throttle can veto KEEP.
                executor.preparation = arms._Preparation(lattice.GRID[18], 0, 13., 0., 0., override_s=1.05)
                for _ in range(4):
                    executor.advance(Command(throttle, 0., 0.))
                executor.evaluate(obs, Command(0., 0., 0.))
                # The one-tick-then-stop margin changes from +0.403 m to -0.679 m.
                self.assertEqual(executor.protective_handoff_mode == "KEEP_LONGITUDINAL", throttle == 0.)

    def test_queued_brakes_veto_keep_with_a_coasting_measurement(self):
        obs = _observation(31, blocked=True, rears=((4.35, 13.),))
        base = Command(0., 0., 0.)
        for revision in (False, True):
            with self.subTest(revision=revision):
                executor = _executor(revision=revision)
                executor.preparation = replace(executor.preparation, v0=14.)
                for _ in range(4):
                    executor.advance(Command(0., 0., 1.))
                scene = arms.observation_to_scene_geometry(
                    obs, executor.config, rear_mode=executor.rear_mode, lane_verifier_version="actual_v1")
                straight = replace(executor.preparation, lateral_dropped=True)
                command = straight.command(obs, base, executor.config)
                accel = arms._command_accel(command, executor.config)
                self.assertEqual(accel, -.95)
                # Construct the two physical timelines independently of the delay helper.
                motions = [arms._LongitudinalMotion(13., ((.2, -8.), (.05, accel),
                                                         (arms._MONITOR_HORIZON - .25, tail)))
                           for tail in (0., accel)]
                coast, held = arms._monitor_rear_margins(obs, executor.config, motions, ())
                self.assertAlmostEqual(coast, -.06034453125)
                self.assertAlmostEqual(held, -1.3916393442622947)
                self.assertTrue(executor._rear_check(obs, scene, straight, False))
                self.assertFalse(executor._command_rear_check(obs, scene, straight, command))
                self.assertLessEqual(executor.rear_margin_m, held + 1.e-12)
                executor.evaluate(obs, base)
                self.assertFalse(executor.last_v42_telemetry["physical_checks"]["rear_ok"])
                self.assertNotEqual(executor.protective_handoff_mode, "KEEP_LONGITUDINAL")
                self.assertIsNone(executor.preparation)

    def test_pending_brakes_survive_feedback_for_older_coasting_commands(self):
        coast, brake = Command(0., 0., 0.), Command(0., 0., 1.)
        for revision, handoff in ((True, False), (False, True), (True, True)):
            for selected in (coast, brake):
                with self.subTest(revision=revision, handoff=handoff, selected=selected):
                    executor = arms.UnifiedContingencyExecutor(
                        "HEGEL_TREE", monitor_version="predictive_v1", lane_verifier_version="actual_v1",
                        enable_owned_revision=revision, enable_protective_handoff=handoff)
                    for tick in range(4):
                        self.assertEqual(executor.evaluate(_observation(tick), selected).u_selected, selected)
                        self.assertEqual(executor.machine.phase, ManeuverPhase.BASE)
                        executor.advance(coast)
                    self.assertEqual(tuple(executor._v42_pending_accels), (-8. * selected.brake,) * 4)
                    self.assertEqual(tuple(executor._v42_applied_accels), (0.,) * 4)
                    obs = _observation(4, front=(42., 0.), rears=((4.35, 13.),))
                    scene = arms.observation_to_scene_geometry(obs, executor.config, lane_verifier_version="actual_v1")
                    fallback = arms._Preparation(lattice.GRID[18], 0, 13., 0., 0., lateral_dropped=True)
                    _, record = executor._shared_predictive_monitor(obs, coast, coast, scene, fallback)
                    # The gentlest front-safe command can still win arbitration
                    # when all rears fail, but must never be certified safe.
                    self.assertEqual(record["selected_mode"], "yield1")
                    self.assertIs(record["unresolved_conflict"], selected == brake)
                    self.assertAlmostEqual(record["rear_margin_m"], -2.69 if selected == brake else .222)

    def test_fractional_delay_includes_the_oldest_twenty_milliseconds(self):
        obs = _observation(31, blocked=True, rears=((5.8, 13.),), front=(30., 2.25))
        for revision in (False, True):
            for delay in (.20, .22):
                with self.subTest(revision=revision, delay=delay):
                    executor = _executor(revision=revision, delay=delay)
                    executor.preparation = replace(executor.preparation, v0=14.)
                    for _ in range(5):
                        executor.advance(Command(0., 0., 1.))
                    self.assertEqual(len(executor._queued_accels), 4)
                    _, slow = executor._v42_delay_bounds(obs)
                    schedule = arms._rear_delay_schedule(obs, delay, slow)
                    durations = [dt for dt, _ in schedule if dt > 0.]
                    expected = ([.02] if delay == .22 else []) + [.05] * 4
                    np.testing.assert_allclose(durations, expected, rtol=0., atol=1.e-15)
                    executor.evaluate(obs, Command(0., 0., 0.))
                    # The unrevised C11 owner releases directly even if a straight brake would fit.
                    expected_mode = "PHYSICAL_FALLBACK" if revision else (
                        "KEEP_LONGITUDINAL" if delay == .20 else "YIELD_RELEASE")
                    self.assertEqual(executor.protective_handoff_mode, expected_mode)
                    self.assertIs(executor.last_v42_telemetry["physical_checks"]["rear_ok"], delay == .20)

    def test_long_delay_cannot_clip_queued_braking_at_three_seconds(self):
        executor = _executor(revision=True, handoff=False, delay=3.2)
        for _ in range(4):
            executor.advance(Command(0., 0., 1.))
        obs = _observation(4, front=(55., 0.), rears=((9., 13.),))
        _, slow = executor._v42_delay_bounds(obs)
        motion = arms._rear_monitor_motion(obs, executor.config, -8., queued_accels=slow)
        self.assertEqual(motion.braking_onset, 3.)
        self.assertAlmostEqual(motion.sample(np.array([3.2]))[1][0], 11.4)
        executor.evaluate(obs, Command(0., 0., 0.))
        self.assertTrue(executor.monitor_record["unresolved_conflict"])
        self.assertLess(executor.monitor_record["rear_margin_m"], 0.)

    def test_partial_queue_uses_opposite_acceleration_bounds_on_the_same_clock(self):
        obs = _observation(31)
        queue = (-8., 3., -4.)
        # The first 50 ms lack feedback. The horizon clips the final slot.
        times = np.array([.05, .10, .15, .175])
        for schedule, speeds in ((arms._delay_schedule, (13., 13., 13.15, 13.15)),
                                 (arms._rear_delay_schedule, (13., 12.6, 12.6, 12.5))):
            motion = arms._LongitudinalMotion(13., schedule(obs, .2, queue, horizon=.175))
            self.assertAlmostEqual(motion.t[-1], .175)
            np.testing.assert_allclose(motion.sample(times)[1], speeds, rtol=0., atol=1.e-13)

    def test_c10_earned_revision_rechecks_tracking_brake_after_quintics_end(self):
        with TemporaryDirectory() as directory:
            tree = Path(directory) / "tree.json"
            leaf = dict(mode="PREP", dv="FIRM", lat="ANY", duration="EARLY", gate="STANDARD")
            tree.write_text(json.dumps(dict(schema="hegel-tree/1", library_version="v2", root=dict(leaf=leaf))))
            executor = arms.UnifiedContingencyExecutor(
                "HEGEL_TREE", tree_json_path=tree, library_version="v2", discover_prior_probe=True,
                monitor_version="predictive_v1", lane_verifier_version="actual_v1", enable_owned_revision=True)
        executor.enable_v42_telemetry()
        executor.machine.phase = ManeuverPhase.COMMITTED
        executor.owner_leaf = executor.tree.ownership.update("COMMITTED", "0")
        executor.preparation = arms._Preparation(
            lattice.GRID[3], 1_450_000_000, 13., 0., 0., braking_ns=1_450_000_000,
            continuation_mode="YIELD_RELEASE")
        initial = dict(kind="pedestrian", front=(13.4, -1.30), rears=((15., 13.),))
        for tick in range(30):
            executor._record_front(_observation(tick, **initial))
        base = Command(0., 0., 0.)
        first = executor.evaluate(_observation(30, **initial), base)
        self.assertTrue(executor.revision_applied)
        self.assertEqual(executor.preparation.revision.target_contract_id, "dv2/y0.4/early")
        executor.advance(first.u_applied)
        # Four coasting feedbacks do not replace the pending selected brake.
        for _ in range(4):
            executor.advance(base)
        obs = _observation(60, rears=((2.101, 13.),))
        # The reference tracking brake is still unsafe in isolation.
        prep = executor.preparation
        command = prep.command(obs, base, executor.config)
        accel = arms._command_accel(command, executor.config)
        self.assertEqual(accel, -1.9)
        coast = arms._monitor_motion(obs, executor.config, 0., (accel,))
        self.assertAlmostEqual(arms._monitor_rear_margins(obs, executor.config, [coast], ())[0], -.121253125)
        scene = arms.observation_to_scene_geometry(
            obs, executor.config, rear_mode=executor.rear_mode, lane_verifier_version="actual_v1")
        self.assertFalse(executor._command_rear_check(obs, scene, prep, command))
        self.assertAlmostEqual(executor.rear_margin_m, -3.826857142857141)
        # A feedback-only anchor would also fail, but it is several ticks old.
        coast_limited = prep.command(obs, base, executor.config, prev_accel=0.)
        self.assertEqual(arms._command_accel(coast_limited, executor.config), -.5)
        self.assertFalse(executor._command_rear_check(obs, scene, prep, coast_limited))
        self.assertAlmostEqual(executor.rear_margin_m, -1.049714285714284)
        # The shared monitor actually issued full braking. The next proposal
        # can release only 0.5 m/s² from that command, despite coasting feedback.
        self.assertEqual(first.u_selected.brake, 1.)
        self.assertEqual(executor.last_applied, base)
        receipt = executor.evaluate(obs, base)
        self.assertEqual(arms._command_accel(receipt.u_proposed, executor.config), -7.5)
        self.assertFalse(executor.last_v42_telemetry["physical_checks"]["rear_ok"])
        self.assertAlmostEqual(executor.rear_margin_m, -26.8)
        self.assertFalse(executor.physically_feasible)
        self.assertEqual(receipt.arbitration_reason, "rear_gap_reject")
        self.assertEqual(receipt.u_selected, base)
        self.assertIsNone(executor.preparation)

    def test_completed_early_quintic_cannot_hide_speed_tracking_brake(self):
        executor = _executor()
        obs = _observation(31, blocked=True, rears=((2.101, 13.),))
        scene = arms.observation_to_scene_geometry(
            obs, executor.config, rear_mode=executor.rear_mode, lane_verifier_version="actual_v1")
        straight = replace(executor.preparation, lateral_dropped=True)
        base = Command(0., 0., 0.)
        self.assertTrue(executor._rear_check(obs, scene, straight, False))
        self.assertAlmostEqual(executor.rear_margin_m, .001)
        command = straight.command(obs, base, executor.config)
        self.assertEqual(arms._command_accel(command, executor.config), -1.9)
        with patch.object(arms, "_monitor_rear_margins", wraps=arms._monitor_rear_margins) as check:
            self.assertFalse(executor._command_rear_check(obs, scene, straight, command))
        self.assertAlmostEqual(executor.rear_margin_m, -3.0570952380952363)
        # Both continuations execute -1.9 after the queue. Only one resumes
        # the measured coasting suffix after that first 50 ms command.
        held, resumed = check.call_args.args[2]
        times = np.array([.2, .25, .3])
        np.testing.assert_allclose(held.sample(times)[1], (13., 12.905, 12.81), rtol=0., atol=1.e-13)
        np.testing.assert_allclose(resumed.sample(times)[1], (13., 12.905, 12.905), rtol=0., atol=1.e-13)
        receipt = executor.evaluate(obs, base)
        self.assertEqual(executor.protective_handoff_mode, "YIELD_RELEASE")
        self.assertIsNone(executor.preparation)
        self.assertEqual(receipt.u_selected.brake, 0.)

    def test_stronger_base_brake_rechecked_on_tick_after_keep(self):
        executor = _executor()
        rears = ((10., 13.),)
        obs = _observation(31, blocked=True, rears=rears, front=(30., 2.25))
        receipt = executor.evaluate(obs, Command(0., 0., 0.))
        self.assertEqual(executor.protective_handoff_mode, "KEEP_LONGITUDINAL")
        self.assertTrue(executor.preparation.lateral_dropped)
        executor.advance(receipt.u_applied)
        receipt = executor.evaluate(_observation(32, rears=rears), Command(0., 0., 1.))
        self.assertEqual(receipt.arbitration_reason, "rear_gap_reject")
        self.assertFalse(executor.last_v42_telemetry["physical_checks"]["rear_ok"])
        # The queued -1.9 tick is also the first brake evidence at 150 ms.
        ego_stop = 13.*.15 + .05*(13. - .5*1.9*.05) + (13. - 1.9*.05)**2/16.
        rear_stop = 13.*(.15 + 1.3) + 13.**2/8.
        self.assertAlmostEqual(executor.rear_margin_m, 10. + ego_stop - rear_stop - 2.1)
        self.assertFalse(executor.physically_feasible)
        self.assertIsNone(executor.preparation)
        self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)

    def test_second_follower_binds_both_executable_continuations(self):
        obs = _observation(31, blocked=True, rears=((10., 13.), (11., 16.)))
        results = []
        for backend in ("python_reference", "c99_lattice_v1"):
            with lattice.use_lattice_backend(backend):
                executor = _executor()
                with patch.object(arms, "continuous_gap_follower_min_gap",
                                  wraps=arms.continuous_gap_follower_min_gap) as check:
                    receipt = executor.evaluate(obs, Command(0., 0., 0.))
                self.assertNotEqual(executor.protective_handoff_mode, "KEEP_LONGITUDINAL")
                self.assertFalse(executor.last_v42_telemetry["physical_checks"]["rear_ok"])
                self.assertEqual({(c.args[2], c.args[4]) for c in check.call_args_list
                                  if c.args[0].shape[0] == 2},
                                 {(g, delay) for g in (10., 11.) for delay in (1., 1.3)})
                results.append((receipt, executor.telemetry(causal_state=True)))
        self.assertEqual(*results)


class TestHandoffFreshness(unittest.TestCase):
    def test_sub_millisteer_is_not_neutral_on_a_straight_preparation(self):
        for revision, handoff in ((True, False), (False, True), (True, True)):
            for blocked, stale in ((False, "lidar"), (True, None), (True, "lidar"), (False, None)):
                with self.subTest(revision=revision, handoff=handoff, blocked=blocked, stale=stale):
                    executor = _executor(revision=revision, handoff=handoff)
                    executor.preparation = arms._Preparation(lattice.GRID[4], 0, 13., 0., 0.)
                    obs = _observation(15, blocked=blocked, stale=stale, waypoints=[[18., .03]])
                    base = TrackSPlanner().propose(obs)
                    self.assertAlmostEqual(base.steer, .000798, places=6)
                    receipt = executor.evaluate(obs, base)
                    clear = not blocked and stale is None
                    self.assertIs(executor.last_v42_telemetry["physical_checks"]["side_ok"], clear)
                    self.assertEqual(receipt.u_selected.steer, base.steer if clear else 0.)

    def test_zero_steering_delta_cannot_hide_a_blocked_handback_ramp(self):
        executor = _executor(revision=True, handoff=False)
        executor.preparation = arms._Preparation(lattice.GRID[4], 0, 13., 0., 0.)
        base = Command(0., .1, 0.)
        first = executor.evaluate(_observation(49), base)
        self.assertEqual(first.u_selected.steer, base.steer)
        executor.advance(first.u_applied)
        receipt = executor.evaluate(_observation(50, blocked=True), base)
        self.assertEqual(receipt.u_selected.steer, 0.)

    def test_straight_preparation_checks_actual_track_s_steering(self):
        for revision, handoff in ((True, False), (False, True), (True, True)):
            for blocked, stale in ((True, "lidar"), (False, "lidar"), (True, None), (False, None)):
                with self.subTest(revision=revision, handoff=handoff, blocked=blocked, stale=stale):
                    executor = _executor(revision=revision, handoff=handoff)
                    executor.preparation = arms._Preparation(lattice.GRID[4], 0, 13., 0., 0.)
                    obs = _observation(15, blocked=blocked, stale=stale, waypoints=[[18., .3002]])
                    base = TrackSPlanner().propose(obs)
                    self.assertAlmostEqual(base.steer, .00798, places=5)
                    # The proposal inherits base steer. Both shift and steering delta are zero.
                    self.assertEqual(executor.preparation.command(obs, base, executor.config).steer, base.steer)
                    receipt = executor.evaluate(obs, base)
                    clear = not blocked and stale is None
                    self.assertIs(executor.last_v42_telemetry["physical_checks"]["side_ok"], clear)
                    self.assertEqual(receipt.u_selected.steer, base.steer if clear else 0.)

    def test_stale_packet_vetoes_preparation_and_fallback_ramp(self):
        for revision, handoff in ((True, False), (False, True), (True, True)):
            for sensor in ("speed", "front", "rear"):
                with self.subTest(sensor=sensor, revision=revision, handoff=handoff):
                    executor = _executor(revision=revision, handoff=handoff)
                    base = Command(0., .1, 0.)
                    receipt = executor.evaluate(_observation(30), base)
                    self.assertGreater(receipt.u_selected.brake, 0.)
                    for tick in (31, 32):
                        executor.advance(receipt.u_applied)
                        receipt = executor.evaluate(_observation(tick, stale=sensor), base)
                        self.assertEqual(receipt.u_selected, base)
                        self.assertEqual(receipt.u_proposed, base)
                        self.assertEqual(receipt.arbitration_reason, "stale_observation")
                        self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
                        self.assertIsNone(executor.preparation)
                        self.assertFalse(executor.physically_feasible)
                        self.assertIn(executor.protective_handoff_mode, (None, "PHYSICAL_FALLBACK"))
                        self.assertEqual(executor.monitor_record["selected_mode"], "pass")

    def test_stale_lidar_drops_base_steering_on_keep_and_next_tick(self):
        executor = _executor()
        base = Command(0., .1, 0.)
        receipt = executor.evaluate(_observation(30), base)
        self.assertGreater(receipt.u_selected.steer, 0.)
        for tick in (31, 32):
            executor.advance(receipt.u_applied)
            receipt = executor.evaluate(_observation(tick, stale="lidar", front=(30., 2.25)), base)
            if tick == 31:
                self.assertEqual(executor.protective_handoff_mode, "KEEP_LONGITUDINAL")
            self.assertTrue(executor.preparation.lateral_dropped)
            self.assertEqual(receipt.u_selected.steer, 0.)
            self.assertTrue(executor.physically_feasible)

    def test_stale_lidar_cannot_restore_base_steering_on_ramp_or_override(self):
        for mode, options in (("BOUNDED_DECEL", dict(front=(29., 0.))),
                              ("YIELD_RELEASE", dict(rears=((2.101, 13.),))),
                              ("SHARED_MONITOR", dict(front=(10., 0.)))):
            with self.subTest(mode=mode):
                executor = _executor()
                for tick in (31, 32):
                    obs = _observation(tick, stale="lidar", **options)
                    receipt = executor.evaluate(obs, Command(0., .1, 0.))
                    if tick == 31:
                        self.assertEqual(executor.protective_handoff_mode, mode)
                    self.assertEqual(receipt.u_selected.steer, 0.)
                    executor.advance(receipt.u_applied)

    def test_stale_speed_keeps_shared_monitor_authority(self):
        executor = _executor()
        receipt = executor.evaluate(_observation(31, stale="speed", front=(10., 0.)), Command(0., 0., 0.))
        self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
        self.assertEqual(executor.protective_handoff_mode, "SHARED_MONITOR")
        self.assertIsNone(executor.preparation)
        self.assertTrue(executor.monitor_record["override_applied"])
        self.assertEqual(receipt.u_selected.brake, 1.)
        self.assertFalse(executor.physically_feasible)

    def test_monitor_record_names_configured_version(self):
        for monitor in ("legacy_v0", "predictive_v1"):
            executor = _executor(monitor=monitor)
            executor.evaluate(_observation(31, blocked=True), Command(0., 0., 0.))
            self.assertEqual(executor.monitor_record["monitor_version"], monitor)
            self.assertEqual(executor.telemetry(causal_state=True)["monitor_record"]["monitor_version"], monitor)
