"""CTRL-01 shifted corridors, vehicle geometry and protective front sweeps."""
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hegel_contingency import contingency_arms as arms, lattice, revision_verifier as rv
from hegel_contingency.contracts import Command
from hegel_contingency.guard import ManeuverPhase
from hegel_contingency.ipc_protocol import encode_msg, make_step
from hegel_contingency.track_s import TrackSObservation, TrackSPlanner


BASE = Command(0., 0., 0.)


def _track(kind, gap, y, speed=0.):
    return dict(kind=kind, gap_m=gap, speed_mps=speed, lateral_m=y)


def _observation(*front, tick=1, blocked=False, rears=(), **geometry):
    ego = dict(speed_mps=13., accel_mps2=0., yaw_rad=0., lateral_offset_m=0.,
               speed_limit_mps=13., curvature_inv_m=0., red_light_stop_dist_m=None,
               lane_width_m=3.6, left_boundary_m=-1.8, right_boundary_m=1.8,
               relative_heading_rad=0., ego_half_length_m=2.25, ego_half_width_m=.9,
               ego_box_offset_x_m=0., ego_box_offset_y_m=0., ego_box_yaw_rad=0., geometry_valid=True)
    ego.update(geometry)
    side = [_track("vehicle", 2., 2., 13.)] if blocked else []
    rear = [_track("vehicle", gap, 0., 13.) for gap in rears]
    return TrackSObservation.from_step(make_step(tick*50_000_000, ego, list(front), rear, side, [], []))


def _executor(prep, *, revision=False, handoff=False, geometry="actual_v1"):
    executor = arms.UnifiedContingencyExecutor(
        "B5", monitor_version="predictive_v1", lane_verifier_version=geometry,
        enable_owned_revision=revision, enable_protective_handoff=handoff)
    executor.machine.phase = ManeuverPhase.COMMITTED
    executor.preparation = prep
    return executor


def _scene(obs, previous=None):
    return arms.observation_to_scene_geometry(obs, previous=previous, lane_verifier_version="actual_v1",
                                              rear_mode="candidate_conditioned")


class SecondaryFrontTest(unittest.TestCase):
    def test_unrevised_primary_and_secondary_apply_the_same_actual_box(self):
        # P0-02. The pedestrian's inner edge at 1.15 m overlaps the right
        # face of the offset ego at 1.25 m even before tracking margins.
        prep = arms._Preparation(lattice.GRID[15], 0, 5., 0., 0., continuation_mode="YIELD_RELEASE")
        offset = _track("pedestrian", 6., 1.55)
        for tracks in ((offset,), (_track("pedestrian", 4., 4.), offset)):
            obs = _observation(*tracks, tick=15, speed_mps=5., ego_half_width_m=1., ego_box_offset_y_m=.25)
            scene = _scene(obs)
            extra = arms._extra_front_obstacles(obs, None, scene)
            self.assertTrue(_executor(prep)._front_solid_check(obs, scene, prep))
            self.assertIs(rv.revised_front_contact(scene, prep, .75, conditional_recovery=True,
                                                   extra_front_obstacles=extra), True)
            for revision, handoff in ((True, False), (False, True), (True, True)):
                with self.subTest(tracks=tracks, revision=revision, handoff=handoff):
                    executor = _executor(prep, revision=revision, handoff=handoff)
                    executor.enable_v42_telemetry()
                    self.assertFalse(executor._front_solid_check(obs, scene, prep))
                    executor.evaluate(obs, BASE)
                    self.assertFalse(executor.last_v42_telemetry["physical_checks"]["front_ok"])
                    if not handoff:
                        self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
            # A default lane verifier must still consume a measured box
            # for this V4.2 owned front check.
            legacy = _executor(prep, revision=True, geometry="legacy")
            legacy.evaluate(obs, BASE)
            self.assertEqual(legacy.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)

    def test_unrevised_visible_tracks_cannot_use_the_hidden_deadline(self):
        # Only 100 ms remain on the old clock. A visible pedestrian needs
        # the full 200 ms response whether it is the primary or secondary.
        prep = arms._Preparation(lattice.GRID[15], 0, 13., 0., 0., override_s=.85)
        pedestrian = _track("pedestrian", 12.25, 0.)
        for tracks in ((pedestrian,), (_track("pedestrian", 8., 4.), pedestrian)):
            obs = _observation(*tracks, tick=15)
            scene = _scene(obs)
            self.assertIsNone(scene.occluder)
            extra = arms._extra_front_obstacles(obs, None, scene)
            motion, _, (margin, _, _) = rv._owned_motion(scene, prep, .75, True, extra)
            self.assertAlmostEqual(motion.switch, .2)
            self.assertAlmostEqual(margin, -.203074, places=6)
            self.assertFalse(_executor(prep, revision=True)._front_solid_check(obs, scene, prep))

    def test_unrevised_crossing_uses_only_its_own_remaining_deadline(self):
        # P0-01. Follow the initially feasible dv2/y0/full profile to tick 25.
        prep = arms._Preparation(lattice.GRID[16], 0, 13., 0., 0., override_s=1.45)
        initial = _scene(_observation(_track("occluder", 20.5, 2.4), tick=0))
        start, _, (margin, _, _) = rv._owned_motion(initial, prep, 0., True, ())
        self.assertAlmostEqual(margin, .107313, places=6)
        gap = 20.5 - start.x(1.25)

        def measured(distance):
            return _observation(_track("occluder", distance, 2.4), tick=25,
                                speed_mps=float(start.v(1.25)), accel_mps2=start.profile.a_long(1.25))

        scene = _scene(measured(gap))
        motion, reveal, (remaining, _, _) = rv._owned_motion(scene, prep, 1.25, True, ())
        self.assertAlmostEqual(motion.switch, .20)
        self.assertAlmostEqual(remaining, margin)
        self.assertAlmostEqual(rv._causal_switch(scene, reveal), 1.10)
        for unanchored in (replace(prep, override_s=None), replace(prep, lateral_dropped=True)):
            motion, _, (causal, _, _) = rv._owned_motion(scene, unanchored, 1.25, True, ())
            self.assertAlmostEqual(motion.switch, 1.10)
            self.assertAlmostEqual(causal, -2.009362, places=6)
        # With the 200 ms delay the current command is already due. Even
        # ideal tracking cannot reserve the stop after another command tick.
        # An extra 20 cm of travel consumes the admitted margin too.
        for lag in (0., .2):
            with self.subTest(lag=lag):
                obs = measured(gap - lag)
                scene = _scene(obs)
                self.assertIs(rv.revised_front_contact(scene, prep, 1.25, conditional_recovery=True), lag > 0.)
                executor = _executor(prep, revision=True)
                executor.enable_v42_telemetry()
                self.assertTrue(prep.stop_due(obs, executor.config))
                command = prep.command(obs, BASE, executor.config)
                self.assertTrue(executor._executable_stop_clear(obs, scene, command, include_hidden=False))
                self.assertFalse(executor._executable_stop_clear(obs, scene, command, include_hidden=True))
                executor.evaluate(obs, BASE)
                self.assertFalse(executor.last_v42_telemetry["physical_checks"]["front_ok"])
                self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)

    def test_all_secondary_tracks_use_measured_velocity_and_scene_horizon(self):
        lead = _track("vehicle", 8., 4.)
        van = _track("occluder", 10., -3.)
        bike = _track("cyclist", 30., -2., 2.)
        previous = _observation(lead, bike, _track("pedestrian", 24.5, 1.65, 5.), tick=0, lateral_offset_m=.2)
        obs = _observation(van, _track("pedestrian", 24., 1.5, 5.), lead, bike, lateral_offset_m=.2)
        scene = replace(_scene(obs, previous), T=2.)
        ped, cyclist = arms._extra_front_obstacles(obs, previous, scene)
        self.assertAlmostEqual(ped.v_y, -3.)
        self.assertAlmostEqual(ped.v_x, 4.)
        self.assertEqual(ped.s_lo, 26.25)
        self.assertAlmostEqual(ped.s_hi, 26.25 + .8 + 4. * 2.)
        self.assertAlmostEqual(ped.y_lo, 1.3)
        self.assertAlmostEqual(ped.y_hi, 2.1)
        self.assertEqual(cyclist, lattice.CorridorObstacle(32.25, 32.25 + 1.8 + 4., -2.3, -1.3, v_x=2.))

    def test_bank_rejects_shift_through_secondary_pedestrian(self):
        # The follower vetoes a hard stop, leaving a rolling lateral successor.
        obs = _observation(_track("vehicle", 8., 4.), _track("pedestrian", 24., 1.65), rears=(8.,))
        scene = _scene(obs)
        prep = arms._Preparation(lattice.GRID[3], 0, 13., 0., 0., continuation_mode="YIELD_RELEASE")
        extra = arms._extra_front_obstacles(obs, None, scene)

        def immediate(obstacles):
            decision = rv.evaluate_owned_revision_bank(
                scene, prep, .05, [lattice.GRID[5]], leaf_path="", prior=.8,
                owned_continuation_mode=prep.continuation_mode, conditional_recovery=True,
                side_clear_fn=lambda shift: True, extra_front_obstacles=obstacles)
            return next(row for row in decision.evaluations if row.delay_s == 0.)

        clear = immediate(())
        self.assertEqual(clear.status, lattice.Feasibility.FEASIBLE)
        self.assertEqual(clear.continuation_mode, "YIELD_RELEASE")
        self.assertEqual(clear.overlay.target_contract_id, "dv0.5/y0.4/early")
        rejected = immediate(extra)
        self.assertEqual(rejected.status, lattice.Feasibility.PHYSICALLY_INFEASIBLE)
        self.assertEqual(rejected.reason, "front")
        self.assertLess(rejected.front_margin, 0.)
        self.assertIsNone(rejected.overlay)

    def test_owned_shift_and_monitor_include_the_second_pedestrian(self):
        obs = _observation(_track("vehicle", 8., 4.), _track("pedestrian", 24., 1.65))
        scene = _scene(obs)
        prep = arms._Preparation(lattice.GRID[3], 0, 13., 0., 0., continuation_mode="YIELD_RELEASE",
                                 revision=rv.RevisionOverlay(50_000_000, 1.47, 0., .4,
                                                             "dv0.5/y0.4/early", "", "YIELD_RELEASE"))
        self.assertFalse(rv.revised_front_contact(scene, prep, .05))
        extra = arms._extra_front_obstacles(obs, None, scene)
        self.assertTrue(rv.revised_front_contact(scene, prep, .05, extra_front_obstacles=extra))
        executor = _executor(prep, revision=True)
        self.assertFalse(arms._predictive_monitor_prefilter(obs, None, executor.config, scene.ego))
        c00_prep = replace(prep, contract=lattice.GRID[5], revision=None)
        _, legacy = _executor(c00_prep)._shared_predictive_monitor(obs, BASE, BASE, scene, c00_prep)
        self.assertEqual(legacy["selected_mode"], "pass")
        command, record = executor._shared_predictive_monitor(obs, BASE, BASE, scene, prep)
        self.assertTrue(record["prefilter_triggered"])
        self.assertTrue(record["override_applied"])
        self.assertGreater(command.brake, 0.)
        receipt = executor.evaluate(obs, BASE)
        self.assertEqual(receipt.arbitration_reason, "physical_veto")
        self.assertFalse(executor.physically_feasible)
        self.assertIsNone(executor.preparation)


class ActualBoxTest(unittest.TestCase):
    def test_offset_pedestrian_contact_survives_the_fallback_to_straight(self):
        obs = _observation(_track("pedestrian", 13.24, 1.60), ego_half_width_m=1., ego_box_offset_y_m=.25)
        scene = _scene(obs)
        prep = arms._Preparation(lattice.GRID[4], 0, 13., 0., 0.)
        centered = replace(scene, ego=replace(scene.ego, box_offset_y=0.))
        self.assertFalse(rv.revised_front_contact(centered, prep, .05))
        self.assertTrue(rv.revised_front_contact(scene, prep, .05))
        c00 = _executor(prep)
        c00.evaluate(obs, BASE)
        self.assertEqual(c00.monitor_record["selected_mode"], "pass")
        self.assertFalse(c00.monitor_record["prefilter_triggered"])
        for revision, handoff in ((True, False), (False, True), (True, True)):
            with self.subTest(revision=revision, handoff=handoff):
                executor = _executor(prep, revision=revision, handoff=handoff)
                receipt = executor.evaluate(obs, BASE)
                self.assertFalse(executor.physically_feasible)
                self.assertEqual(receipt.u_selected.brake, 1.)
                self.assertTrue(executor.monitor_record["prefilter_triggered"])
                self.assertAlmostEqual(executor.monitor_record["front_margin_m"], -.0225)

    def test_bounded_decel_rechecks_the_full_vehicle_width(self):
        obs = _observation(_track("vehicle", 15., 2.2), tick=15, blocked=True, ego_half_width_m=1.25)
        prep = arms._Preparation(lattice.GRID[18], 0, 13., 0., 0., override_s=1.5)
        executor = _executor(prep, handoff=True)
        scene = _scene(obs)
        profiles = [arms._monitor_motion(obs, executor.config, a) for a in (-1.5, -3., -4.5)]
        self.assertEqual(arms._monitor_front_margins(obs, None, scene, profiles), [math.inf]*3)
        margins = arms._monitor_front_margins(obs, None, scene, profiles, v42_geometry=True)
        self.assertLess(max(margins), 0.)
        receipt = executor.evaluate(obs, BASE)
        self.assertEqual(executor.protective_handoff_mode, "SHARED_MONITOR")
        self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
        self.assertEqual(receipt.u_selected.brake, 1.)

    def test_monitor_does_not_shrink_the_fallback_without_valid_geometry(self):
        obs = _observation(_track("vehicle", 12., 2.10), geometry_valid=False)
        prep = arms._Preparation(lattice.GRID[4], 0, 13., 0., 0.)
        executor = _executor(prep, handoff=True)
        for version in ("actual_v1", "legacy"):
            scene = arms.observation_to_scene_geometry(obs, executor.config, lane_verifier_version=version)
            command, record = executor._shared_predictive_monitor(obs, BASE, BASE, scene, prep)
            self.assertEqual(command.brake, 1.)
            self.assertAlmostEqual(record["front_margin_m"], -1.2625)

    def test_oriented_box_and_heading_cover_both_axes(self):
        obs = _observation(_track("pedestrian", 13.30, 0.), ego_box_offset_x_m=.25,
                           ego_box_offset_y_m=-.2, ego_box_yaw_rad=-.1)
        scene = _scene(obs)
        ego = scene.ego
        x = 2.25 * math.cos(.1) + .9 * math.sin(.1) + ego.pos_margin_s
        y = .9 * math.cos(.1) + 2.25 * math.sin(.1) + ego.lateral_tracking_margin_m
        actual = rv.front_box_bounds(ego)
        for face, expected in zip(actual, (-x, x, -.2-y, -.2+y)):
            self.assertAlmostEqual(face, expected)
        prep = arms._Preparation(lattice.GRID[4], 0, 13., 0., 0.)
        self.assertTrue(rv.revised_front_contact(scene, prep, .05))
        self.assertEqual(actual, rv.front_box_bounds(replace(ego, box_offset_x=0.)))
        aligned = replace(ego, box_yaw_rad=0.)
        self.assertFalse(rv.revised_front_contact(replace(scene, ego=aligned), prep, .05))
        stop = arms._monitor_motion(obs, arms.TrackSConfig(), -8.)
        margin, = arms._monitor_front_margins(obs, None, scene, [stop], v42_geometry=True)
        self.assertAlmostEqual(margin, 13.30 + 2.25 - x - (13.*.2 + 13.**2/16.))
        shift = rv.combined_profile(scene, arms._Preparation(lattice.GRID[5], 0, 13., 0., 0.), .05)
        for expanded in (rv.front_box_bounds(ego, shift), rv.front_box_bounds(replace(ego, psi0=.03))):
            for i in (0, 2):
                self.assertLess(expanded[i], actual[i])
                self.assertGreater(expanded[i+1], actual[i+1])

    def test_bumper_gap_already_accounts_for_longitudinal_box_offset(self):
        obs = _observation(_track("vehicle", .86, 2.03), speed_mps=2.4,
                           ego_half_width_m=1.25, ego_box_offset_x_m=-.4)
        scene = _scene(obs)
        prep = arms._Preparation(lattice.GRID[4], 0, 2.4, 0., 0.)
        # Evaluate the hazard alone so a benign solid veto cannot mask an
        # incorrect near face in the owned revision sweep.
        self.assertTrue(rv.revised_front_contact(replace(scene, extra_solids=()), prep, .05))
        for revision, handoff in ((True, False), (False, True), (True, True)):
            with self.subTest(revision=revision, handoff=handoff):
                executor = _executor(prep, revision=revision, handoff=handoff)
                receipt = executor.evaluate(obs, BASE)
                self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
                self.assertEqual(executor.monitor_record["selected_mode"], "emergency")
                self.assertEqual(receipt.u_selected.brake, 1.)
                self.assertAlmostEqual(executor.monitor_record["front_margin_m"], -.08)


class ProtectiveFrontTest(unittest.TestCase):
    def test_rolling_keep_reserves_a_hidden_stop_on_the_next_tick(self):
        # P0-03. The rolling suffix escapes the crossing, but an executable
        # brake leaves the stopped car inside it, even without a STOP deadline.
        for override in (.95, None):
            with self.subTest(override=override):
                executor = arms.UnifiedContingencyExecutor(
                    "HEGEL_TREE", library_version="v3", monitor_version="predictive_v1",
                    lane_verifier_version="actual_v1", enable_protective_handoff=True)
                executor.enable_v42_telemetry()
                executor.machine.phase = ManeuverPhase.COMMITTED
                executor.preparation = arms._Preparation(
                    lattice.GRID[18], 0, 13., 0., 0., override_s=override, continuation_mode="YIELD_RELEASE")
                # The pedestrian intersects the shift but clears a straight KEEP.
                first = _observation(_track("pedestrian", 30., 1.7), tick=14, blocked=True)
                receipt = executor.evaluate(first, BASE)
                self.assertFalse(executor._physical_checks["front_ok"])
                self.assertEqual(executor.protective_handoff_mode, "KEEP_LONGITUDINAL")
                self.assertTrue(executor.preparation.lateral_dropped)
                executor.advance(receipt.u_applied)
                obs = _observation(_track("occluder", 4., 5.), tick=15)
                scene = _scene(obs, first)
                brake = Command(0., 0., 1.)
                self.assertTrue(executor._front_solid_check(obs, scene, executor.preparation))
                self.assertTrue(executor._executable_stop_clear(obs, scene, brake, include_hidden=False))
                self.assertFalse(executor._executable_stop_clear(obs, scene, brake, include_hidden=True))
                receipt = executor.evaluate(obs, brake)
                self.assertFalse(executor.last_v42_telemetry["physical_checks"]["front_ok"])
                self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
                self.assertIsNone(executor.preparation)
                self.assertEqual(receipt.u_selected, brake)

    def test_pending_fifo_preserves_both_acceleration_signs_and_partial_slots(self):
        obs = _observation(speed_mps=22.5, accel_mps2=1.)
        pending = (3., -8., -8., -8.)
        for delay, expected in ((.17, ((.02, 3.), (.05, -8.), (.05, -8.), (.05, -8.))),
                                (.22, ((.02, 1.), (.05, 3.), (.05, -8.), (.05, -8.), (.05, -8.)))):
            with self.subTest(delay=delay):
                schedule = arms._fifo_delay_schedule(obs, delay, pending)
                slots = [(dt, a) for dt, a in schedule if dt > 0.]
                for (dt, a), (duration, accel) in zip(slots, expected, strict=True):
                    self.assertAlmostEqual(dt, duration)
                    self.assertEqual(a, accel)

    def test_mixed_fifo_cannot_clear_opposite_faces_of_the_same_crossing(self):
        brake = Command(0., 0., 1.)
        pending, applied = (3., -8., -8., -8.), (-8., 3., 3., 3.)
        prep = arms._Preparation(lattice.GRID[18], 0, 22.5, 0., 0., override_s=1.5)
        for track in (_track("occluder", 25.5, 5.7), _track("pedestrian", 32., 6.7, 1.5)):
            obs = _observation(track, tick=15, blocked=True, speed_mps=22.5, accel_mps2=3.)
            scene = _scene(obs)
            # All three profiles stop before lateral entry. The bounding stops
            # clear opposite faces, but the actual four queued commands do not.
            queues = ((-8.,) * 4, (3.,) * 4, pending)
            motions = [arms._LongitudinalMotion(22.5, [(.05, a) for a in q] + [(4., -8.)])
                       for q in queues]
            slow, fast, actual = arms._monitor_front_margins(
                obs, None, scene, motions, v42_geometry=True, v42_monitor=True)
            self.assertAlmostEqual(slow, .259375)
            self.assertAlmostEqual(fast, .510625)
            self.assertAlmostEqual(actual, -1.29265625)
            for revision, handoff in ((True, False), (False, True), (True, True)):
                with self.subTest(kind=track["kind"], revision=revision, handoff=handoff):
                    executor = _executor(prep, revision=revision, handoff=handoff)
                    executor._v42_pending_accels.extend(pending)
                    executor._v42_applied_accels.extend(applied)
                    self.assertFalse(executor._executable_stop_clear(obs, scene, brake))
                    executor.evaluate(obs, brake)
                    self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
                    self.assertIsNone(executor.preparation)
                    self.assertTrue(executor.monitor_record["unresolved_conflict"])
                    # The reachable interval contains the midpoint of [31.9, 37.4].
                    self.assertAlmostEqual(executor.monitor_record["front_margin_m"], -2.75)

    def test_hidden_crossing_after_six_seconds_vetoes_bounded_decel(self):
        obs = _observation(_track("occluder", 4., 9.6), tick=15, blocked=True)
        prep = arms._Preparation(lattice.GRID[18], 0, 13., 0., 0., override_s=1.5)
        brake = Command(0., 0., 1.)
        for revision, handoff in ((True, False), (False, True), (True, True)):
            with self.subTest(revision=revision, handoff=handoff):
                executor = _executor(prep, revision=revision, handoff=handoff)
                receipt = executor.evaluate(obs, brake)
                self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
                if handoff:
                    self.assertEqual(executor.protective_handoff_mode, "PHYSICAL_FALLBACK")
                self.assertEqual(receipt.u_selected, brake)
                self.assertTrue(executor.monitor_record["unresolved_conflict"])
                self.assertAlmostEqual(executor.monitor_record["front_margin_m"], -2.7375)

    def test_hidden_and_secondary_actors_veto_all_three_straight_alternatives(self):
        hidden = _observation(_track("occluder", 10., 2.4), tick=15, blocked=True)
        obstacle = _scene(hidden).obstacle
        self.assertEqual((obstacle.s_lo, obstacle.s_hi, obstacle.v_y), (18.75, 19.55, -1.5))
        secondary = _observation(_track("vehicle", 8., 4.), _track("pedestrian", 12., 0.),
                                 tick=15, blocked=True)
        for obs in (hidden, secondary):
            with self.subTest(front=obs.visible_front_tracks):
                prep = arms._Preparation(lattice.GRID[18], 0, 13., 0., 0., override_s=1.5)
                executor = _executor(prep, handoff=True)
                scene = _scene(obs)
                self.assertFalse(executor._front_solid_check(obs, scene, replace(prep, lateral_dropped=True)))
                profiles = [arms._monitor_motion(obs, executor.config, a) for a in (-1.5, -3., -4.5)]
                margins = arms._monitor_front_margins(
                    obs, None, scene, profiles, v42_geometry=True,
                    extra_front_obstacles=arms._extra_front_obstacles(obs, None, scene))
                self.assertLess(max(margins), 0.)
                # Exercise YIELD_RELEASE independently of the blocked-side bank.
                self.assertIsNone(executor._protective_handoff(
                    obs, BASE, scene, prep, front_ok=True, rear_ok=False, side_ok=True, lane_ok=True))
                receipt = executor.evaluate(obs, BASE)
                if obs is hidden:
                    # Only the virtual crossing allows a sustained brake
                    # after the three strict-clear options fail.
                    self.assertEqual(executor.machine.phase, ManeuverPhase.COMMITTED)
                    self.assertEqual(executor.protective_handoff_mode, "BOUNDED_DECEL")
                    self.assertEqual(executor.preparation.protective_decel_mps2, -5.)
                    self.assertEqual(receipt.u_selected.brake, 5. / executor.config.ego_brake_mps2)
                else:
                    self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
                    self.assertIsNone(executor.preparation)

    def test_hidden_sweep_uses_onset_clear_and_both_velocity_components(self):
        obs = _observation(_track("occluder", 10., 2.4))
        scene = _scene(obs)
        actor = lattice.CorridorObstacle(19., 19.8, 2., 2.8, t_onset=1., t_clear=1.6, v_x=3., v_y=-2.)
        profiles = [arms._monitor_motion(obs, arms.TrackSConfig(), 0.)]

        def margin(**changes):
            modeled = replace(scene, obstacle=replace(actor, **changes))
            return arms._monitor_front_margins(obs, None, modeled, profiles, v42_geometry=True)[0]

        # First lateral entry is at 1.475 s. At 1.6 s the near face has
        # moved for 0.6 s, while the ego has traveled for the full 1.6 s.
        self.assertAlmostEqual(margin(), -2.35)
        self.assertAlmostEqual(margin(v_x=10.), 1.85)
        self.assertEqual(margin(t_clear=1.45), math.inf)
        self.assertEqual(margin(v_y=-.1), math.inf)


class MonitorPathTest(unittest.TestCase):
    def test_base_shared_monitor_and_commands_are_bitwise_identical(self):
        # The empty tree always routes PASS. The first two tracks are outside
        # the frozen monitor but would trigger the owned geometry prefilter.
        traces = {}
        for name in ("B0_emg", "C00", "C10", "C01", "C11"):
            executor = arms.UnifiedContingencyExecutor(
                "B0_emg" if name == "B0_emg" else "HEGEL_TREE", library_version="v3",
                monitor_version="predictive_v1", lane_verifier_version="actual_v1",
                enable_owned_revision=name in ("C10", "C11"), enable_protective_handoff=name in ("C01", "C11"))
            trace = []
            for tick, (gap, y) in enumerate(((46., 0.), (15., 2.58), (33., 0.), (22., 0.), (12., 0.))):
                obs = _observation(_track("vehicle", gap, y), tick=tick, rears=(9.,), blocked=True,
                                   ego_half_width_m=1.25, ego_box_offset_y_m=.2)
                receipt = executor.evaluate(obs, Command(.4, .1, 0.))
                self.assertEqual(executor.machine.phase, ManeuverPhase.BASE)
                self.assertIsNone(executor.preparation)
                trace.append(dict(monitor=executor.monitor_record, selected=asdict(receipt.u_selected)))
                executor.advance(BASE)
            self.assertEqual([row["monitor"]["selected_mode"] for row in trace],
                             ["pass", "pass", "yield2", "yield3", "emergency"])
            traces[name] = encode_msg(dict(trace=trace))
            self.assertEqual(traces[name], traces["B0_emg"], name)

    def test_late_crossing_exit_between_ticks_bounds_held_motion(self):
        obs = _observation(_track("pedestrian", 112.3, 6.62, .75), speed_mps=10., ego_half_width_m=1.25)
        scene = _scene(obs)
        executor = arms.UnifiedContingencyExecutor(
            "B0_emg", lane_verifier_version="actual_v1", enable_owned_revision=True)
        # At 11.20 s a coasting ego is still clear. It reaches the near
        # face at 11.22 s, just before the pedestrian leaves at 11.226... s.
        leave = (6.62 + 1.8 + lattice._ROUND_OFF_M) / .75
        horizon = arms._v42_sweep_horizon(obs, None, executor.config, (), scene)
        self.assertAlmostEqual(horizon, leave)
        margin, = executor._executable_front_margins(
            obs, scene, (0.,), (), (), horizon=horizon, include_hidden=False)
        self.assertAlmostEqual(margin, 112.2 - 10. * leave)

    def test_prefilter_uses_measured_direction_for_late_entry(self):
        obs = _observation(_track("pedestrian", 8.4, 6.6, .75), speed_mps=10., ego_half_width_m=1.25)
        for y, approaching in ((6.6375, True), (6.5625, False)):
            with self.subTest(previous_y=y):
                prior = _observation(_track("pedestrian", 8.9, y, .75), tick=0,
                                     speed_mps=10., ego_half_width_m=1.25)
                self.assertEqual(arms._predictive_monitor_prefilter(
                    obs, prior, arms.TrackSConfig(), _scene(obs, prior).ego, v42_geometry=True), approaching)

    def test_slow_crosser_reaches_stopped_ego_after_six_seconds(self):
        blocker = _track("vehicle", 13.5, 2.03)
        ped = _track("pedestrian", 8.4, 6.6, .75)
        prep = arms._Preparation(lattice.GRID[4], 0, 10., 0., 0.)
        # Entry is at 6.4 s. The blocker alone would admit yield3. Include
        # a much later entry from the other side with no prefilter trigger
        # except the approaching pedestrian itself.
        for tracks in ((blocker, ped), (ped,), (_track("pedestrian", 8.4, -6.6, .001),)):
            obs = _observation(*tracks, speed_mps=10., ego_half_width_m=1.25)
            for revision, handoff in ((True, False), (False, True), (True, True)):
                with self.subTest(tracks=tracks, revision=revision, handoff=handoff):
                    executor = _executor(prep, revision=revision, handoff=handoff)
                    receipt = executor.evaluate(obs, BASE)
                    self.assertEqual(executor.monitor_record["selected_mode"], "emergency")
                    self.assertEqual(receipt.u_selected.brake, 1.)
                    self.assertAlmostEqual(executor.monitor_record["front_margin_m"], .05)

    def test_late_visible_crosser_requires_emergency_even_behind_a_blocker(self):
        blocker = _track("vehicle", 13.5, 2.03)
        ped = _track("pedestrian", 8.4, 6.6, 1.5)
        prep = arms._Preparation(lattice.GRID[4], 0, 10., 0., 0.)
        for revision, handoff in ((True, False), (False, True), (True, True)):
            for tracks in ((blocker, ped), (ped,)):
                with self.subTest(revision=revision, handoff=handoff, tracks=tracks):
                    executor = _executor(prep, revision=revision, handoff=handoff)
                    obs = _observation(*tracks, speed_mps=10., ego_half_width_m=1.25)
                    self.assertEqual(arms._lateral_velocity(ped, obs, None), -1.5)
                    # The pedestrian enters at 3.2 s. A held yield3 passes
                    # its far face, but braking after one tick stops inside it.
                    receipt = executor.evaluate(obs, BASE)
                    self.assertEqual(executor.monitor_record["selected_mode"], "emergency")
                    self.assertEqual(receipt.u_selected.brake, 1.)
                    self.assertAlmostEqual(executor.monitor_record["front_margin_m"], .05)

    def test_v42_prefilter_covers_late_entry_beyond_legacy_range(self):
        obs = _observation(_track("pedestrian", 36.35, 6.6, 1.5), speed_mps=22.5)
        prep = arms._Preparation(lattice.GRID[4], 0, 22.5, 0., 0.)
        for version in ("legacy", "actual_v1"):
            with self.subTest(version=version):
                executor = _executor(prep, revision=True, geometry=version)
                receipt = executor.evaluate(obs, BASE)
                self.assertEqual(executor.monitor_record["selected_mode"], "emergency")
                self.assertEqual(receipt.u_selected.brake, 1.)
                self.assertAlmostEqual(executor.monitor_record["front_margin_m"], .109375)

    def test_decelerating_lead_at_actual_box_edge_blocks_brake_relaxation(self):
        prep = arms._Preparation(lattice.GRID[4], 0, 13., 0., 0.)
        for revision, handoff in ((True, False), (False, True), (True, True)):
            for prior_speed in (12., 13.):
                with self.subTest(revision=revision, handoff=handoff, prior_speed=prior_speed):
                    executor = _executor(prep, revision=revision, handoff=handoff)
                    executor.previous = _observation(_track("vehicle", 35., 2.2, prior_speed), tick=0)
                    obs = _observation(_track("vehicle", 35., 2.2, 12.), ego_half_width_m=1.25,
                                       ego_box_offset_y_m=.1, rears=(8.,))
                    receipt = executor.evaluate(obs, Command(0., 0., 1.))
                    self.assertEqual(receipt.u_selected.brake, 1. if prior_speed > 12. else 1.5/8.)
                    self.assertIs(executor.monitor_record["unresolved_conflict"], prior_speed > 12.)

    def test_default_monitor_c10_keeps_actual_box_beyond_the_occlusion_range(self):
        obs = _observation(_track("occluder", 46., 2.2), speed_mps=20., ego_half_width_m=1.25)
        self.assertIsNone(_scene(obs))
        executor = arms.UnifiedContingencyExecutor(
            "B5", lane_verifier_version="actual_v1", enable_owned_revision=True)
        executor.machine.phase = ManeuverPhase.COMMITTED
        executor.preparation = arms._Preparation(lattice.GRID[4], 0, 20., 0., 0.)
        receipt = executor.evaluate(obs, BASE)
        self.assertEqual(executor.machine.phase, ManeuverPhase.RECOVERING)
        # At 20 m/s even yield3 reaches 48.44 m before stopping.
        self.assertEqual(executor.monitor_record["selected_mode"], "emergency")
        self.assertEqual(receipt.u_selected.brake, 1.)

    def test_override_and_full_base_brake_drop_the_shift(self):
        obs = _observation(_track("pedestrian", 13.4, -1.14), ego_box_offset_y_m=.05)
        scene = _scene(obs)
        prep = arms._Preparation(lattice.GRID[5], 0, 13., 0., 0.)
        yield1 = arms._monitor_motion(obs, arms.TrackSConfig(), -1.5)
        shifted, = arms._monitor_front_margins(obs, None, scene, [yield1], prep, v42_geometry=True)
        straight, = arms._monitor_front_margins(obs, None, scene, [yield1], v42_geometry=True)
        self.assertGreater(shifted, 0.)
        self.assertAlmostEqual(straight, -2.75)
        for brake, mode in ((0., "emergency"), (1., "base"), (.75, "emergency"), (.9, "base")):
            with self.subTest(brake=brake):
                executor = _executor(prep, revision=True)
                receipt = executor.evaluate(obs, Command(0., 0., brake))
                self.assertEqual(executor.machine.phase, ManeuverPhase.COMMITTED)
                self.assertGreater(receipt.u_proposed.steer, 0.)
                self.assertEqual(executor.monitor_record["selected_mode"], mode)
                if brake == .9:
                    # At .75 the straight stop after one tick penetrates
                    # the box. The stronger partial brake preserves clearance.
                    self.assertEqual(receipt.u_selected, receipt.u_proposed)
                    self.assertGreater(executor.monitor_record["front_margin_m"], 0.)
                else:
                    self.assertEqual(receipt.u_selected, Command(0., 0., 1.))
                    self.assertAlmostEqual(executor.monitor_record["front_margin_m"], .1375)

    def test_straight_yield_drops_the_shift_even_at_the_same_brake(self):
        obs = _observation(_track("pedestrian", 18., 1.65), tick=6)
        prep = arms._Preparation(lattice.GRID[5], 0, 13., 0., 0.)
        executor = _executor(prep, revision=True)
        base = Command(0., 0., 1.5 / 8.)
        receipt = executor.evaluate(obs, base)
        self.assertGreater(receipt.u_proposed.steer, .001)
        self.assertEqual(receipt.u_proposed.brake, base.brake)
        self.assertEqual(executor.monitor_record["selected_mode"], "yield1")
        self.assertEqual(receipt.u_selected, base)

    def test_earned_lateral_revision_cannot_relax_track_s_braking(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "tree.json"
            leaf = dict(mode="PREP", dv="LIGHT", lat="ANY", duration="EARLY", gate="STANDARD")
            path.write_text(json.dumps(dict(schema="hegel-tree/1", library_version="v2", root=dict(leaf=leaf))))
            executor = arms.UnifiedContingencyExecutor(
                "HEGEL_TREE", tree_json_path=path, library_version="v2", monitor_version="predictive_v1",
                lane_verifier_version="actual_v1", discover_prior_probe=True, enable_owned_revision=True)
        executor.machine.phase = ManeuverPhase.COMMITTED
        executor.preparation = arms._Preparation(lattice.GRID[3], 1_450_000_000, 13., 0., 0.,
                                                 continuation_mode="YIELD_RELEASE")
        executor.owner_leaf = executor.tree.ownership.update("COMMITTED", "0")
        planner = TrackSPlanner(executor.config)

        def pedestrian(tick):
            ped = _track("pedestrian", 13.4 + (31 - tick) * .65, -1.14)
            return _observation(ped, tick=tick, rears=(8.,), ego_box_offset_y_m=.05)

        for tick in range(30):
            executor._record_front(pedestrian(tick))
        for tick, margin in ((30, .7875), (31, .1375)):
            obs = pedestrian(tick)
            base = planner.propose(obs)
            receipt = executor.evaluate(obs, base)
            if tick == 30:
                self.assertTrue(executor.revision_applied)
                self.assertEqual(executor._revision_decision.overlay.target_contract_id, lattice.GRID[5].contract_id)
                self.assertEqual(executor.tree.ownership.revision_count, 1)
            self.assertEqual(base.brake, 1.)
            self.assertEqual(receipt.u_selected, base)
            self.assertAlmostEqual(executor.monitor_record["front_margin_m"], margin)
            self.assertTrue(executor.monitor_record["unresolved_conflict"])
            self.assertFalse(executor.physically_feasible)
            planner.apply_feedback(receipt.u_applied)
            executor.advance(receipt.u_applied)

    def test_wide_vehicle_on_recovery_after_fallback_and_bounded_decel(self):
        prep = arms._Preparation(lattice.GRID[18], 0, 13., 0., 0., override_s=1.5)
        for gap, mode, brake in ((15., "SHARED_MONITOR", 1.), (22., "BOUNDED_DECEL", .5625)):
            with self.subTest(gap=gap):
                executor = _executor(prep, handoff=True)
                first = _observation(_track("vehicle", gap, 2.2), tick=15, blocked=True, ego_half_width_m=1.25)
                receipt = executor.evaluate(first, BASE)
                self.assertEqual(executor.protective_handoff_mode, mode)
                self.assertEqual(receipt.u_selected.brake, brake)
                self.assertIsNone(executor.preparation)
                executor.advance(receipt.u_applied)
                obs = _observation(_track("vehicle", gap - .65, 2.2), tick=16, blocked=True, ego_half_width_m=1.25)
                receipt = executor.evaluate(obs, BASE)
                self.assertEqual(executor.machine.phase, ManeuverPhase.RECOVERING)
                accel = arms._command_accel(receipt.u_proposed, executor.config)
                ramp = arms._monitor_motion(obs, executor.config, accel)
                margin, = arms._monitor_front_margins(obs, first, _scene(obs, first), [ramp], v42_geometry=True)
                self.assertLess(margin, 0.)
                if gap == 15.:
                    self.assertAlmostEqual(margin, -2.433333333333333)
                self.assertTrue(executor.monitor_record["prefilter_triggered"])
                self.assertEqual(receipt.u_selected.brake, 1.)
                self.assertAlmostEqual(executor.monitor_record["front_margin_m"], gap - .65 - 13.2625)

    def test_owned_prefilter_includes_offset_and_tracking_margin(self):
        # The inner face at 1.58 m overlaps 1.25 + .2 + .15,
        # but would clear if only the .1 m position margin were included.
        # Only the parked vehicle also vetoes the benign continuation.
        prep = arms._Preparation(lattice.GRID[4], 0, 13., 0., 0.)
        for kind, y, phase in (("vehicle", 2.58, ManeuverPhase.PHYSICAL_FALLBACK),
                               ("pedestrian", 1.98, ManeuverPhase.COMMITTED)):
            obs = _observation(_track(kind, 15., y), ego_half_width_m=1.25, ego_box_offset_y_m=.2)
            for revision, handoff in ((True, False), (False, True), (True, True)):
                with self.subTest(kind=kind, revision=revision, handoff=handoff):
                    executor = _executor(prep, revision=revision, handoff=handoff)
                    receipt = executor.evaluate(obs, BASE)
                    self.assertEqual(executor.machine.phase, phase)
                    self.assertTrue(executor.monitor_record["prefilter_triggered"])
                    self.assertEqual(receipt.u_selected.brake, 1.)
                    self.assertAlmostEqual(executor.monitor_record["front_margin_m"], 1.7375)

    def test_hidden_pedestrian_and_rear_conflict_survive_rejected_handoff(self):
        obs = _observation(_track("occluder", 10., 2.4), tick=15, blocked=True, rears=(8.,))
        prep = arms._Preparation(lattice.GRID[18], 0, 13., 0., 0., override_s=1.5)
        executor = _executor(prep, handoff=True)
        base = Command(0., 0., 1.)
        receipt = executor.evaluate(obs, base)
        self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
        self.assertIsNone(executor.preparation)
        self.assertEqual(receipt.u_selected, base)
        self.assertTrue(executor.monitor_record["prefilter_triggered"])
        self.assertAlmostEqual(executor.monitor_record["front_margin_m"], 3.2375)
        self.assertLess(executor.monitor_record["rear_margin_m"], 0.)
        self.assertTrue(executor.monitor_record["unresolved_conflict"])
        self.assertFalse(executor.physically_feasible)

    def test_hidden_pedestrian_does_not_initiate_braking_on_a_coasting_command(self):
        obs = _observation(_track("occluder", 10., 2.4))
        active = arms._Preparation(lattice.GRID[1], 0, 13., 0., 0.)
        for version in ("actual_v1", "legacy"):
            scene = arms.observation_to_scene_geometry(obs, lane_verifier_version=version)
            executor = arms.UnifiedContingencyExecutor(
                "B5", monitor_version="predictive_v1", lane_verifier_version=version, enable_owned_revision=True)
            for prep in (None, active, replace(active, lateral_dropped=True)):
                with self.subTest(version=version, prep=prep):
                    command, record = executor._shared_predictive_monitor(obs, BASE, BASE, scene, prep)
                    self.assertEqual(command, BASE)
                    self.assertFalse(record["override_applied"])
                    self.assertIsNone(record["front_margin_m"])

    def test_base_passes_parked_van_without_visible_front_hazard(self):
        for revision, handoff in ((True, False), (False, True), (True, True)):
            for base in (BASE, Command(.3, 0., 0.)):
                for rears in ((), (8.,)):
                    with self.subTest(revision=revision, handoff=handoff, base=base, rears=rears):
                        executor = arms.UnifiedContingencyExecutor(
                            "B0_emg", monitor_version="predictive_v1", lane_verifier_version="actual_v1",
                            enable_owned_revision=revision, enable_protective_handoff=handoff)
                        obs = _observation(_track("occluder", 10., 2.4), rears=rears)
                        receipt = executor.evaluate(obs, base)
                        self.assertEqual(executor.machine.phase, ManeuverPhase.BASE)
                        self.assertEqual(executor.monitor_record["selected_mode"], "pass")
                        self.assertFalse(executor.monitor_record["override_applied"])
                        self.assertEqual(receipt.u_selected, base)
