"""Executable protective braking with a delayed actuator and a regenerated crossing."""
from collections import deque
from dataclasses import replace
import math
import unittest
from unittest.mock import patch

from hegel_contingency import contingency_arms as arms, lattice, revision_verifier as rv
from hegel_contingency.contracts import Command
from hegel_contingency.guard import ManeuverPhase

from test_ctrl02_witness import CONFIG, GAP, TICK_NS, _executor, _observation, _scene, _v42b_executor


BASE = Command(1., 0., 0.)


def _rear(obs, gap, speed):
    rear = dict(kind="vehicle", gap_m=gap, speed_mps=speed)
    return replace(obs, visible_rear_tracks=(rear,))


def _lagged_frame():
    # Rounded tick-94 state. The gap gives -0.050 m with the original
    # admitted dv6 overlay and a clear visible van on the right.
    return _observation(94, 9.6713, 12.09, -3.5, -.066)


class TestBoundedDecel(unittest.TestCase):
    def _enter(self):
        executor = _v42b_executor(handoff=True)
        prep = executor.preparation
        self.assertNotIn("protective_decel_mps2", prep.causal_state())
        self.assertNotIn("speed_floor_mps", prep.causal_state())
        receipt = executor.evaluate(_lagged_frame(), Command(.96, 0., 0.))
        executor.advance(receipt.u_applied)
        self.assertEqual(receipt.arbitration_reason, "protective_handoff_bounded_decel")
        self.assertFalse(executor._physical_checks["front_ok"])
        self.assertEqual(executor.preparation, replace(prep, lateral_dropped=True,
                                                       protective_decel_mps2=-5., speed_floor_mps=prep.v0-6.))
        self.assertEqual(executor.preparation.effective_lateral, 0.)
        self.assertAlmostEqual(executor.preparation.causal_state()["speed_floor_mps"], 8.608)
        return executor, _observation(95, 9.07, 11.87, -4., -.066)

    def _delayed_trace(self, handoff, slots):
        # Exercise both the observed lag and the full configured 300 ms.
        executor = _v42b_executor(handoff=handoff)
        profile = rv.combined_profile(_scene(_observation(78, GAP)), executor.preparation, 1.)
        speed, accel, gap = 13.643, -.614, GAP
        queue = deque([accel]*slots)
        entry = 94 if slots == 5 else 91
        floor = executor.preparation.v0 - 6.
        minimum = speed
        trace = []
        # Include the last protective commands that arrive after release.
        for tick in range(78, 118 + slots):
            y = profile.y(min(.80, (tick-78)*.05))
            obs = _observation(tick, gap, speed, accel, y)
            if tick == 94 and slots == 5:
                _, _, (margin, _, _) = rv._owned_motion(_scene(obs), executor.preparation, 1.8, True, ())
                self.assertAlmostEqual(margin, -.05079, places=5)
                self.assertAlmostEqual(speed, 12.146, places=3)
            base = Command(.96, 0., 0.) if tick == 94 else BASE
            receipt = executor.evaluate(obs, base)
            executor.advance(receipt.u_applied)
            command = receipt.u_selected
            trace.append((receipt, executor.telemetry(causal_state=True), executor.preparation))
            if tick < entry:
                self.assertEqual(receipt.arbitration_reason, "preventive_braking")
                self.assertEqual(executor.machine.phase, ManeuverPhase.COMMITTED)
            elif not handoff:
                self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
                self.assertEqual(command, base)
                self.assertIsNone(executor.protective_handoff_mode)
                break
            elif tick < 114:
                self.assertEqual(executor.machine.phase, ManeuverPhase.COMMITTED, tick)
                self.assertEqual(executor.protective_handoff_mode, "BOUNDED_DECEL", tick)
                self.assertEqual(executor.continuation_mode, "BOUNDED_DECEL")
                self.assertTrue(executor._physical_checks["rear_ok"])
                self.assertEqual(executor._physical_checks["front_ok"], tick != entry)
                self.assertEqual((command.steer, command.throttle), (0., 0.))
                self.assertGreater(command.brake, 0., tick)
                self.assertEqual(executor.preparation.speed_floor_mps, floor)
                predicted = speed + sum(a * .05 for a in queue)
                self.assertGreaterEqual(predicted + .05 * arms._command_accel(command, CONFIG), floor, tick)
            elif tick < 117:
                self.assertEqual(receipt.guard_state, "OUT")
                self.assertEqual(executor.machine.phase, ManeuverPhase.RECOVERING)
                self.assertIsNone(executor.preparation)
                self.assertEqual(receipt.arbitration_reason, "recovery_handoff")
                self.assertGreater(command.throttle, 0.)
                self.assertLess(command.throttle, 1.)
            else:
                self.assertEqual(executor.machine.phase, ManeuverPhase.BASE)
                self.assertTrue(executor.tree.ownership.can_start)
                self.assertEqual(command, base)
            queue.append(arms._command_accel(command, CONFIG))
            accel = queue.popleft()
            gap -= .05 * (speed + .025 * accel)
            speed += .05 * accel
            minimum = min(minimum, speed)
        self.assertGreaterEqual(minimum, floor - 1.e-6)
        if handoff:
            self.assertLess(minimum, floor + .15)
        return repr(trace).encode()

    def test_lag_through_emergence_and_28_n_handback_are_bitwise_equal(self):
        traces = []
        for backend in ("c99_lattice_v1", "python_reference"):
            with lattice.use_lattice_backend(backend):
                traces.append([self._delayed_trace(handoff, slots)
                               for slots in (5, 6) for handoff in (False, True)])
        self.assertEqual(*traces)

    def test_floor_tapers_then_holds_and_preserves_stronger_base_braking(self):
        executor, obs = self._enter()
        prep = executor.preparation
        floor = prep.speed_floor_mps
        for delta, expected in ((2., -5.), (.25, -1.), (.15, -.6), (.1, -.4), (1.e-10, 0.), (0., 0.), (-.5, 0.)):
            current = replace(obs, ego=dict(obs.ego, speed_mps=floor + delta))
            command = prep.command(current, BASE, CONFIG)
            self.assertEqual((command.steer, command.throttle), (0., 0.))
            self.assertAlmostEqual(arms._command_accel(command, CONFIG), expected)
        # One -5 command is in flight. It will consume the last .25 m/s.
        current = replace(obs, ego=dict(obs.ego, speed_mps=floor + .25, accel_mps2=0.))
        self.assertAlmostEqual(executor._queued_braking_dv(current), -.25)
        self.assertEqual(executor.evaluate(current, BASE).u_selected, Command(0., 0., 0.))
        self.assertEqual(executor.preparation, prep)

    def test_queued_brakes_count_on_entry_and_matching_base_releases_the_hold(self):
        for delta in (0., .1):
            executor = _v42b_executor(handoff=True)
            for _ in range(6):
                executor.advance(Command(0., 0., 5./6.))
            obs = _observation(94, 6., 8.608 + 1.5 + delta, 0., -.066)
            mode, prep, command = executor._protective_handoff(
                obs, BASE, _scene(obs), executor.preparation,
                front_ok=False, rear_ok=True, side_ok=True, lane_ok=True)
            self.assertEqual(mode, "BOUNDED_DECEL")
            self.assertIsNotNone(prep.protective_decel_mps2)
            self.assertAlmostEqual(arms._command_accel(command, CONFIG), -delta / .25)

        for base in (Command(0., 0., 0.), Command(0., 0., .95)):
            executor, obs = self._enter()
            at_floor = replace(obs, ego=dict(obs.ego, speed_mps=executor.preparation.speed_floor_mps))
            receipt = executor.evaluate(at_floor, base)
            self.assertEqual(receipt.u_selected, base)
            self.assertFalse(executor._physical_checks["front_ok"])
            self.assertIsNone(executor.preparation)
            self.assertEqual(executor.machine.phase, ManeuverPhase.RECOVERING)

    def test_tick_113_coasting_base_cannot_justify_equal_hidden_margins(self):
        # Rounded Round-2 five-slot state after BASE started coasting at
        # tick 109. The new taper no longer reaches this below-floor state.
        executor, _ = self._enter()
        coast = Command(0., 0., 0.)
        for a in (-1.696843, -.696843, 0., 0., 0., 0.):
            executor.advance(Command(0., 0., -a / CONFIG.ego_brake_mps2))
        obs = _observation(113, .380309, 7.892842, -1.696843, -.066747)
        scene = _scene(obs)
        fast, slow = executor._v42_delay_bounds(obs)
        margins = executor._executable_front_margins(
            obs, scene, (0., 0.), fast, slow, horizon=8., include_hidden=True, hidden_only=True, stop_only=True)
        self.assertEqual(margins[0], margins[1])
        self.assertAlmostEqual(margins[0], -.9802, places=4)
        self.assertEqual(executor._protective_front_checks(obs, scene, coast, (0.,)), [False])
        receipt = executor.evaluate(obs, coast)
        self.assertFalse(executor._physical_checks["front_ok"])
        self.assertEqual(receipt.u_selected, coast)
        self.assertIsNone(executor.preparation)
        self.assertEqual(executor.machine.phase, ManeuverPhase.RECOVERING)

    def test_previous_strong_brake_cannot_leak_into_a_floor_handback(self):
        executor, obs = self._enter()
        obs = replace(obs, ego=dict(obs.ego, speed_mps=8.54))
        # Even a light BASE brake is stronger than the current zero hold.
        # Interpolating from last tick's -5 would command excessive braking.
        brake = Command(0., 0., .04)
        receipt = executor.evaluate(obs, brake)
        self.assertEqual(receipt.u_selected, brake)
        self.assertEqual(receipt.arbitration_reason, "recovery_handoff")
        self.assertIsNone(executor.preparation)

    def test_rank_actual_rear_safe_commands_and_reject_unsettled_followers(self):
        executor = _v42b_executor(handoff=True)
        obs = _rear(_lagged_frame(), 8., 6.)
        scene = _scene(obs)
        _, slow = executor._v42_delay_bounds(obs)
        targets = (-5., -4.5, -3.5, -2.5)
        margins = arms._executable_rear_margins(obs, CONFIG, targets, slow, ())
        self.assertEqual([m >= 0. for m in margins], [False, False, False, True])

        def choose():
            return executor._protective_handoff(obs, BASE, scene, executor.preparation,
                                                 front_ok=False, rear_ok=True, side_ok=True, lane_ok=True)

        mode, prep, command = choose()
        self.assertEqual((mode, prep.protective_decel_mps2), ("BOUNDED_DECEL", -2.5))
        self.assertEqual(arms._command_accel(command, CONFIG), -2.5)
        self.assertEqual(executor.rear_margin_m, margins[-1])
        for invalid in (-math.inf, math.inf, math.nan):
            with patch.object(arms, "_executable_rear_margins",
                              side_effect=[[-1.]*3, [invalid]*4]):
                self.assertIsNone(choose())

    def test_new_follower_immediately_vetoes_or_releases(self):
        for gap, mode in ((9.07, "PHYSICAL_FALLBACK"), (30., "YIELD_RELEASE")):
            executor, _ = self._enter()
            obs = _rear(_observation(95, gap, 11.87, -4., -.066), 8., 6.)
            with patch.object(arms, "revised_rear_gap", side_effect=AssertionError("retired suffix")):
                receipt = executor.evaluate(obs, BASE)
            self.assertFalse(executor._physical_checks["rear_ok"])
            self.assertIsNone(executor.preparation)
            self.assertEqual(executor.protective_handoff_mode, mode)
            if mode == "PHYSICAL_FALLBACK":
                self.assertEqual(receipt.arbitration_reason, "rear_gap_reject")
                self.assertEqual(receipt.u_selected, BASE)
            else:
                self.assertEqual(receipt.arbitration_reason, "protective_handoff_yield_release")
                self.assertGreaterEqual(executor.rear_margin_m, 0.)
                self.assertLessEqual(receipt.u_selected.brake, 1./CONFIG.ego_brake_mps2)

    def test_visible_primary_secondary_and_solid_preempt_protection(self):
        pedestrian = dict(kind="pedestrian", gap_m=4., lateral_m=0., speed_mps=0.)
        off_path = dict(pedestrian, gap_m=2., lateral_m=4.)
        solid = dict(pedestrian, kind="occluder", gap_m=10.)
        for actors in ((pedestrian,), (off_path, pedestrian), (solid,)):
            executor, obs = self._enter()
            obs = replace(obs, visible_front_tracks=(*obs.visible_front_tracks, *actors))
            receipt = executor.evaluate(obs, BASE)
            self.assertFalse(executor._physical_checks["front_ok"])
            self.assertIsNone(executor.preparation)
            self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
            self.assertEqual(receipt.arbitration_reason, "visible_emergency")
            self.assertTrue(executor.monitor_record["override_applied"])
            self.assertEqual(receipt.u_selected, Command(0., 0., 1.))

    def test_freshness_recovery_lane_and_actual_steering_remain_binding(self):
        for sensor in ("speed", "front", "rear", "lidar"):
            executor = _v42b_executor(handoff=True)
            obs = _lagged_frame()
            packets = tuple(replace(p, capture_ns=p.capture_ns-TICK_NS) if p.sensor == sensor else p
                            for p in obs.packets)
            executor.evaluate(replace(obs, packets=packets), BASE)
            self.assertIsNone(executor.preparation)
            self.assertNotEqual(executor.protective_handoff_mode, "BOUNDED_DECEL")
            executor, obs = self._enter()
            packets = tuple(replace(p, capture_ns=p.capture_ns-TICK_NS) if p.sensor == sensor else p
                            for p in obs.packets)
            receipt = executor.evaluate(replace(obs, packets=packets), BASE)
            self.assertEqual(receipt.arbitration_reason, "stale_observation")
            self.assertIsNone(executor.preparation)
            self.assertFalse(executor._physical_checks["sensors_fresh"])
        executor, obs = self._enter()
        executor.evaluate(replace(obs, ego=dict(obs.ego, geometry_valid=False)), BASE)
        self.assertFalse(executor._physical_checks["lane_ok"])
        self.assertIsNone(executor.preparation)
        executor, obs = self._enter()
        blocked = dict(kind="vehicle", gap_m=1., lateral_m=1.5, speed_mps=10.)
        receipt = executor.evaluate(replace(obs, visible_side_tracks=(blocked,)), Command(1., .1, 0.))
        self.assertEqual(receipt.u_selected.steer, 0.)
        self.assertEqual(executor.protective_handoff_mode, "BOUNDED_DECEL")

    def test_completed_or_coasting_ownership_cannot_start_another_brake(self):
        executor, obs = self._enter()
        executor.preparation = replace(executor.preparation, handback_s=1.85)
        receipt = executor.evaluate(obs, BASE)
        self.assertEqual(receipt.guard_state, "ACTIVE")
        self.assertEqual(executor.machine.phase, ManeuverPhase.RECOVERING)
        self.assertIsNone(executor.preparation)

        executor = _executor(handoff=True)
        obs = _observation(96, 10., 12.6, 0.)
        prep = executor.preparation
        self.assertGreater(arms._command_accel(prep.command(obs, BASE, CONFIG), CONFIG), -.5)
        for base in (BASE, Command(0., 0., .57/6.)):
            self.assertIsNone(executor._protective_handoff(
                obs, base, _scene(obs), prep, front_ok=False, rear_ok=True, side_ok=True, lane_ok=True))

    def test_verified_lateral_only_preparation_cannot_inherit_base_braking(self):
        config = replace(CONFIG, ego_brake_mps2=4.)
        executor = arms.UnifiedContingencyExecutor(
            "B5", config, monitor_version="predictive_v1", lane_verifier_version="actual_v1",
            enable_protective_handoff=True)
        contract = next(q for q in lattice.GRID_V3 if q.contract_id == "dv0/y-0.15/full")
        prep = arms._Preparation(contract, 0, 13., 0., 0., override_s=1.6)
        initial = arms.observation_to_scene_geometry(
            _observation(0, 42., 13., 0.), config, lane_verifier_version="actual_v1")
        bank = rv.evaluate_owned_revision_bank(initial, prep, 0., (), leaf_path="", prior=.9,
                                               conditional_recovery=True, side_clear_fn=lambda _: True)
        self.assertEqual(bank.keep_eval.reason, "verified")
        executor.machine.phase = ManeuverPhase.COMMITTED
        executor.preparation = prep
        obs = _observation(15, 23., 14.6, 0.)
        base = Command(0., 0., .57/4.)
        self.assertAlmostEqual(arms._command_accel(prep.command(obs, base, config), config), -.57)
        executor.evaluate(obs, base)
        self.assertFalse(executor._physical_checks["front_ok"])
        self.assertIsNone(executor.preparation)
        self.assertNotEqual(executor.protective_handoff_mode, "BOUNDED_DECEL")
