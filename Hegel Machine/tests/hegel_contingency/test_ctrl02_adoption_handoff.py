"""First-command STOP and sustained brake entry under both feedback conventions."""
from collections import deque
import unittest
from unittest.mock import patch

from hegel_contingency import contingency_arms as arms, lattice
from hegel_contingency.contracts import Command
from hegel_contingency.guard import ManeuverPhase
from hegel_contingency.ipc_protocol import make_step
from hegel_contingency.track_s import TrackSObservation

from test_ctrl02_witness import BASE, CONFIG, _observation, _scene, _v42b_executor


def _drive(executor, obs, base, queue):
    receipt = executor.evaluate(obs, base)
    queue.append(receipt.u_selected)
    executor.advance(queue.popleft())
    return receipt


def _b5():
    return arms.UnifiedContingencyExecutor(
        "B5", CONFIG, monitor_version="predictive_v1", lane_verifier_version="actual_v1",
        enable_protective_handoff=True)


class TestAdoptionAndHandoff(unittest.TestCase):
    def _check_feedback(self, replay):
        for slots in (0, 6):
            with self.subTest(slots=slots):
                with lattice.use_lattice_backend("python_reference"):
                    expected = replay(slots)
                with lattice.use_lattice_backend("c99_lattice_v1"):
                    self.assertEqual(replay(slots), expected)

    def _adoption(self, slots):
        executor = _b5()
        obs = _observation(0, .43, 7.2, 0.)
        front = [dict(obs.visible_front_tracks[0], lateral_m=12.5)]
        obs = TrackSObservation.from_step(make_step(obs.decision_ns, obs.ego, front, [], [], [[10., 0.]], []))
        queue = deque([Command(0., 0., 0.)] * slots)
        # Capture the new preparation before a veto releases it.
        with (patch.object(executor, "_command_rear_check", wraps=executor._command_rear_check) as rear,
              patch.object(executor, "_executable_stop_clear", wraps=executor._executable_stop_clear) as stop):
            receipt = _drive(executor, obs, BASE, queue)
        _, scene, prep, command, *_ = rear.call_args.args
        self.assertAlmostEqual(prep.override_s, .35)
        self.assertTrue(prep.stop_due(obs, CONFIG))
        nominal = executor._immediate[prep.contract.contract_id].front_margin
        # Replay with the empty pre-issue queue, before this tick entered it.
        target = arms._command_accel(command, CONFIG)
        margin, = _b5()._executable_front_margins(
            obs, _scene(obs), (target,), (), (), horizon=16., include_hidden=True, stop_only=True)
        self.assertAlmostEqual(nominal, .004198321, places=9)
        self.assertAlmostEqual(margin, -.009952458, places=9)
        stop.assert_any_call(obs, scene, command, include_hidden=True)
        self.assertFalse(executor._physical_checks["front_ok"])
        self.assertFalse(executor.physically_feasible)
        self.assertEqual(receipt.arbitration_reason, "physical_veto")
        return repr((receipt, nominal, margin, executor.telemetry(causal_state=True))).encode()

    def test_stop_due_on_the_first_adopted_command_checks_hidden_crossing(self):
        self._check_feedback(self._adoption)

    def _handoff(self, slots):
        executor = _v42b_executor(handoff=True)
        throttle = Command(1., 0., 0.)
        queue = deque([throttle] * slots)
        first = _drive(executor, _observation(86, 6.7, 10.155, 3.), throttle, queue)
        self.assertEqual(first.arbitration_reason, "preventive_braking")
        obs = _observation(87, 6.1885, 10.305, 3.)
        scene = _scene(obs)
        prep = executor.preparation
        raw = arms._command_accel(prep.command(obs, throttle, CONFIG), CONFIG)
        command = executor._owned_command(obs, scene, prep, throttle)
        limited = arms._command_accel(command, CONFIG)
        self.assertAlmostEqual(raw, -.543862218, places=9)
        self.assertAlmostEqual(limited, -.490365351, places=9)
        self.assertLess(raw, -.5)
        self.assertGreaterEqual(limited, -.5)
        fast, slow = executor._v42_delay_bounds(obs)
        margin, = executor._executable_front_margins(
            obs, scene, (-5.,), fast, slow, horizon=16., include_hidden=True, hidden_only=True, stop_only=True)
        self.assertAlmostEqual(margin, -1.193002083, places=9)
        receipt = _drive(executor, obs, throttle, queue)
        self.assertEqual(receipt.u_proposed, command)
        self.assertEqual(receipt.arbitration_reason, "physical_veto")
        self.assertEqual(executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
        self.assertNotEqual(executor.protective_handoff_mode, "BOUNDED_DECEL")
        self.assertIsNone(executor.preparation)
        return repr((first, receipt, raw, limited, margin, executor.telemetry(causal_state=True))).encode()

    def test_only_the_jerk_limited_preparation_can_authorize_sustained_braking(self):
        self._check_feedback(self._handoff)
