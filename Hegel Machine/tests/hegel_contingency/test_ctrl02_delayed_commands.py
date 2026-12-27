"""Closed-loop delayed commands for revised preparations and sustained braking."""
from collections import deque
from dataclasses import asdict, replace
import math
import unittest
from unittest.mock import patch

from hegel_contingency import contingency_arms as arms, lattice, revision_verifier as rv
from hegel_contingency.contracts import Command
from hegel_contingency.guard import ManeuverPhase
from hegel_contingency.track_s import DT

from test_ctrl02_bounded_decel import _lagged_frame, _rear
from test_ctrl02_witness import BASE, CONFIG, GAP, _executor, _observation, _scene, _v42b_executor


def _drive(executor, queue, gap, speed, issued, delayed, head=DT):
    """Only the feedback changes between harnesses. Both plants run the same FIFO."""
    queue.append(issued)
    delivered = queue.popleft()
    executor.advance(delivered if delayed else issued)
    accel = arms._command_accel(delivered, executor.config)
    gap -= head * (speed + .5 * head * accel)
    speed += head * accel
    if head < DT:
        # A fractional delay delivers the next command partway through this tick.
        tail = DT - head
        following = arms._command_accel(queue[0], executor.config)
        gap -= tail * (speed + .5 * tail * following)
        speed += tail * following
        accel = (head * accel + tail * following) / DT
    return gap, speed, accel


class TestDelayedCommands(unittest.TestCase):
    def _parity(self, replay, *args):
        with lattice.use_lattice_backend("python_reference"):
            expected = replay(*args)
        with lattice.use_lattice_backend("c99_lattice_v1"):
            self.assertEqual(replay(*args), expected)

    def _revised(self, a0, slots, side, delayed):
        executor = _executor()
        executor.enable_v42_telemetry()
        executor.preparation = replace(executor.preparation, a0=a0)
        if side < 0:
            for _, frame in executor._front_history:
                frame["visible_front_tracks"][0]["lateral_m"] *= -1.
        gap, speed, accel = GAP, 13.643, -.614
        queue = deque([Command(0., 0., -accel / CONFIG.ego_brake_mps2)] * slots)
        target = f"dv6.5/y{-.15 * side:g}/yield"
        trace = []
        issued, delivered = [], []
        for tick in range(78, 111):
            y = 0. if tick == 78 else profile.y((tick - 78) * DT)
            obs = _observation(tick, gap, speed, accel, y)
            if side < 0:
                van = dict(obs.visible_front_tracks[0], lateral_m=-3.2 - y)
                obs = replace(obs, visible_front_tracks=(van,))
            with (patch.object(executor, "_command_rear_check", wraps=executor._command_rear_check) as rear,
                  patch.object(executor, "_executable_stop_clear", wraps=executor._executable_stop_clear) as front):
                receipt = executor.evaluate(obs, BASE)
            self.assertEqual(executor.revision_applied, tick == 78)
            self.assertEqual(executor.selected_contract_id, target, tick)
            self.assertEqual(executor.machine.phase, ManeuverPhase.COMMITTED, tick)
            self.assertEqual(receipt.arbitration_reason, "preventive_braking", tick)
            self.assertTrue(all(executor._physical_checks.values()), tick)
            if tick == 78:
                scene = _scene(obs)
                profile = rv.combined_profile(scene, executor.preparation, 1.)
                self.assertEqual(scene.ego.j_max, 10.)
                # No prior command was submitted to this seeded owner.
                self.assertEqual(receipt.u_applied, executor.preparation.command(obs, BASE, CONFIG))
            # Check the whole command, including suppressed steering under full braking.
            self.assertEqual(rear.call_args.args[3], receipt.u_selected, tick)
            self.assertEqual(front.call_args.args[2], receipt.u_selected, tick)
            issued.append(receipt.u_selected)
            delivered.append(queue[0])
            gap, speed, accel = _drive(executor, queue, gap, speed, receipt.u_selected, delayed)
            trace.append((receipt, executor.telemetry(causal_state=True), executor._physical_checks))
        # Exclude the launch prefill and drain the tail so the delivered
        # sequence also covers the anchor cutoff at ticks 107 -> 108.
        delivered = delivered[slots:] + list(queue)
        self.assertEqual(delivered, issued)
        for commands in (issued, delivered):
            accels = [arms._command_accel(c, CONFIG) for c in commands]
            peak = max(abs(a - b) / DT for a, b in zip(accels, accels[1:]))
            self.assertLessEqual(peak, scene.ego.j_max + 1.e-9)
        return repr((trace, issued, delivered)).encode()

    def test_feedback_jerk_across_anchor_cutoff_with_delayed_actuation(self):
        for slots in (5, 6):
            for a0, side in ((-.1, 1), (.251, 1), (.251, -1)):
                for delayed in (False, True):
                    with self.subTest(a0=a0, slots=slots, side=side, delayed=delayed):
                        self._parity(self._revised, a0, slots, side, delayed)

    def test_worker_reset_discards_issued_and_applied_commands(self):
        worker = arms.UnifiedPolicyWorkerServer()
        config = dict(asdict(CONFIG), arm="B5", enable_protective_handoff=True)
        worker.handle(dict(cmd="reset", config=config, episode_id="first", mode="contingency"))
        issued = worker.executor.evaluate(_observation(0, 38., 17., 0.), BASE).u_selected
        worker.executor.advance(Command(0., 0., 1.))
        self.assertEqual(worker.executor._v42_last_issued_accel, arms._command_accel(issued, CONFIG))
        worker.handle(dict(cmd="reset", config=config, episode_id="next", mode="contingency"))
        self.assertIsNone(worker.executor._v42_last_issued_accel)
        self.assertFalse(worker.executor._v42_pending_accels)
        self.assertFalse(worker.executor._queued_accels)

    def _first_revision(self, prior, base, expected):
        executor = _executor()
        executor.advance(Command(0., 0., -prior / CONFIG.ego_brake_mps2))
        with (patch.object(executor, "_command_rear_check", wraps=executor._command_rear_check) as rear,
              patch.object(executor, "_executable_stop_clear", wraps=executor._executable_stop_clear) as front):
            receipt = executor.evaluate(_observation(78, GAP), base)
        self.assertTrue(executor.revision_applied)
        self.assertEqual(receipt.arbitration_reason, "preventive_braking")
        self.assertAlmostEqual(arms._command_accel(receipt.u_applied, CONFIG), expected)
        self.assertEqual(rear.call_args.args[3], receipt.u_applied)
        self.assertEqual(front.call_args.args[2], receipt.u_applied)
        return repr(receipt).encode()

    def test_first_revision_checks_the_rate_limited_command_and_respects_base(self):
        # Tick 77 was owned. Exercise both rate limits and a stronger BASE
        # brake which must still reach both physical checks unchanged.
        hard = Command(0., 0., .75)
        for prior, base, expected in ((-4., BASE, -3.5), (-1., BASE, -1.5), (-1., hard, -4.5)):
            with self.subTest(prior=prior, base=base):
                self._parity(self._first_revision, prior, base, expected)

    def _b5_replay(self, first_rear, delayed, fractional):
        config = replace(CONFIG, ego_delay_s=.22) if fractional else CONFIG
        executor = arms.UnifiedContingencyExecutor(
            "B5", config, monitor_version="predictive_v1", lane_verifier_version="actual_v1",
            enable_protective_handoff=True)
        gap, speed, accel = (36., 17.7, 0.) if fractional else (38., 17., 0.)
        queue = deque([Command(0., 0., 0.)] * (5 if fractional else 6))
        head = config.ego_delay_s - 4 * DT if fractional else DT
        base = Command(1., 0., 0.)
        trace = []
        for tick in range(first_rear):
            receipt = executor.evaluate(_observation(tick, gap, speed, accel), base)
            gap, speed, accel = _drive(executor, queue, gap, speed, receipt.u_selected, delayed, head)
            if not fractional:
                self.assertEqual(executor.selected_contract_id, "dv3/y0.4/early", tick)
                self.assertEqual(executor.protective_handoff_mode, "BOUNDED_DECEL" if tick >= 15 else None, tick)
            trace.append((receipt, executor.telemetry(causal_state=True)))
        pending = tuple(arms._command_accel(c, config) for c in queue)
        self.assertEqual(tuple(executor._v42_pending_accels), pending)
        return executor, _observation(first_rear, gap, speed, accel), pending, trace

    def _sustained(self):
        executor, frame, queue, trace = self._b5_replay(29, False, False)
        obs = _rear(frame, 30., 5.)
        speed, accel = obs.ego["speed_mps"], obs.ego["accel_mps2"]
        base = Command(1., 0., 0.)

        self.assertEqual(queue, tuple(executor._queued_accels))
        command = executor.preparation.command(obs, base, CONFIG, queued_dv=executor._queued_braking_dv(obs))
        target = arms._command_accel(command, CONFIG)
        self.assertAlmostEqual(target, -.220199, places=6)
        # Build the two pulse continuations independently. Every queued
        # brake is weaker than the current measurement in this frame.
        self.assertGreater(min(queue), accel)
        slow = [(DT, accel)] * 6
        held = arms._LongitudinalMotion(speed, slow + [(3. - CONFIG.ego_delay_s, target)])
        pulse = arms._LongitudinalMotion(speed, slow + [(DT, target)])
        actual = arms._LongitudinalMotion(speed, [(DT, a) for a in queue] + [(DT, target)])
        self.assertAlmostEqual(pulse.v[-1], 13.883991, places=6)
        self.assertAlmostEqual(actual.v[-1], 14.044040, places=6)
        margins = arms._monitor_rear_margins(obs, CONFIG, (held, pulse, actual), ())
        self.assertAlmostEqual(min(margins[:2]), 13.021827, places=6)
        self.assertEqual(margins[2], -math.inf)
        x, v = actual.sample(arms._MONITOR_TICKS)
        self.assertEqual(lattice.continuous_gap_follower_min_gap(
            x, v, 30., 5., 1.6, CONFIG.follower_brake_mps2, DT), -math.inf)

        receipt = executor.evaluate(obs, base)
        self.assertFalse(executor._physical_checks["rear_ok"])
        self.assertFalse(executor.physically_feasible)
        self.assertEqual(receipt.arbitration_reason, "rear_gap_reject")
        self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
        self.assertIsNone(executor.preparation)
        return repr((trace, margins, receipt, executor.telemetry(causal_state=True))).encode()

    def test_unsettled_fifo_pulse_vetoes_sustained_braking(self):
        self._parity(self._sustained)

    def _pending_rear(self, tick, rear, delayed, fractional, expected):
        executor, frame, pending, trace = self._b5_replay(tick, delayed, fractional)
        config = executor.config
        base = Command(1., 0., 0.)
        obs = _rear(frame, *rear)
        if expected is not None:
            self.assertEqual(executor.protective_handoff_mode, "BOUNDED_DECEL")
            command = executor.preparation.command(obs, base, config, queued_dv=executor._queued_braking_dv(obs))
            target = arms._command_accel(command, config)
            # Independently integrate the physical FIFO, including the first 20 ms.
            schedule = [(.02 if fractional else DT, pending[0])] + [(DT, a) for a in pending[1:]]
            self.assertAlmostEqual(sum(dt for dt, _ in schedule), config.ego_delay_s)
            profiles = [arms._LongitudinalMotion(obs.ego["speed_mps"], schedule + [(duration, target)])
                        for duration in (3. - config.ego_delay_s, DT)]
            margins = arms._monitor_rear_margins(obs, config, profiles, ())
            self.assertAlmostEqual(min(margins), expected, places=6)
            trace.append((pending, target, margins))
        receipt = executor.evaluate(obs, base)
        self.assertFalse(executor._physical_checks["rear_ok"])
        self.assertFalse(executor.physically_feasible)
        self.assertEqual(receipt.arbitration_reason, "rear_gap_reject")
        if expected == -math.inf:
            self.assertIsNone(executor.rear_margin_m)
        elif expected is not None and expected < 0.:
            self.assertAlmostEqual(executor.rear_margin_m, expected, places=6)
        return repr((trace, receipt, executor.telemetry(causal_state=True))).encode()

    def test_pending_fifo_rear_vetoes_hold_and_unsettled_pulse(self):
        for delayed in (False, True):
            with self.subTest(tick=29, delayed=delayed):
                # With immediate feedback the pending queue clears, but the slow envelope vetoes.
                self._parity(self._pending_rear, 29, (16., 20.), delayed, False,
                             -3.151276 if delayed else .158689)
            with self.subTest(tick=30, delayed=delayed):
                self._parity(self._pending_rear, 30, (30., 5.), delayed, False, -math.inf)

    def test_fractional_rear_replay_preserves_the_oldest_twenty_ms(self):
        self._parity(self._pending_rear, 28, (14.5, 20.), False, True, -3.961732)
        # With popped feedback the hold gets a front veto at 27. Check
        # both the same frame and a frame while that hold is still active.
        self._parity(self._pending_rear, 28, (14.5, 20.), True, True, None)
        self._parity(self._pending_rear, 23, (14.5, 20.), True, True, -2.945892)

    def _handoff(self, anchor):
        executor = _v42b_executor(handoff=True)
        for _ in range(5):
            executor.advance(Command(0., 0., 0.))
        executor.advance(Command(0., 0., -anchor / CONFIG.ego_brake_mps2))
        executor._v42_pending_accels.extend(executor._queued_accels)
        executor._v42_last_issued_accel = anchor
        obs = _rear(_lagged_frame(), 30., 6.)
        # Only the slow envelope vetoes the -3.5 hold in either case.
        holds = [arms._LongitudinalMotion(obs.ego["speed_mps"], prefix + [(2.7, -3.5)])
                 for prefix in ([(.3, obs.ego["accel_mps2"])], [(.25, 0.), (DT, anchor)])]
        slow, actual = arms._monitor_rear_margins(obs, CONFIG, holds, ())
        self.assertAlmostEqual(slow, -1.137563, places=6)
        self.assertAlmostEqual(actual, .289101 if anchor == 0. else .282490, places=6)
        handoff = executor._protective_handoff(
            obs, BASE, _scene(obs), executor.preparation, front_ok=False, rear_ok=True, side_ok=True, lane_ok=True)
        if anchor == 0.:
            # A prior coast limits the preparation to exactly the ineligible threshold.
            owned = executor._owned_command(obs, _scene(obs), executor.preparation, BASE)
            self.assertEqual(arms._command_accel(owned, CONFIG), -.5)
            self.assertIsNone(handoff)
            return repr((slow, actual, owned)).encode()
        mode, prep, command = handoff
        self.assertEqual((mode, prep.protective_decel_mps2), ("BOUNDED_DECEL", -2.5))
        self.assertEqual(arms._command_accel(command, CONFIG), -2.5)
        return repr((slow, actual, prep, command, executor.rear_margin_m)).encode()

    def test_slow_delay_still_vetoes_a_fifo_safe_hold(self):
        self._parity(self._handoff, 0.)
        self._parity(self._handoff, -.1)
