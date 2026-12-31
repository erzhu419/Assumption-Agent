"""Offline Track N regression tests against the Bench2DriveZoo conventions."""
import ast
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

from hegel_contingency import track_n_vad
from hegel_contingency.track_n_vad import (
    Command, CommandReceipt, PlannerAdapter, PreventiveContract, canonical_digest,
    VAD_DT, VAD_WAYPOINT_TIMES, VadContingencyAdapter, VadPIDController,
    carla_local_to_vad_xy, modulate_vad_trajectory, postprocess_vad_control,
    run_track_n_day2_acceptance, select_vad_command_index, select_vad_trajectory,
    vad_desired_speed, vad_xy_to_carla_local, validate_vad_observation,
)

if sys.version_info >= (3, 10):
    from hegel_contingency.lattice import BASE, GRID
else:
    # Exercise the same modulation parameters without importing the offline lattice.
    BASE = "base"
    GRID = (PreventiveContract(BASE, 0., 0., 1.),) + tuple(
        PreventiveContract("test", dv, lateral, fraction)
        for dv in (.5, 1., 2., 3.) for lateral in (-.4, 0., .4) for fraction in (.6, 1.))


CHANGE = PreventiveContract("slow-right", 1., .4, .6)


def observation(i=0):
    steps = np.zeros((6, 6, 2), dtype=np.float32)
    steps[:, :, 0] = np.arange(6)[:, None] * .05
    steps[:, :, 1] = 2.
    return dict(ego_fut_preds=steps, SPEED=np.float64(3.9), command_near=-1,
                local_command_xy=np.array([6., 12.]), timestamp_ns=i * 50_000_000)


def windows(pid):
    return tuple(pid.turn_controller._window), tuple(pid.speed_controller._window)


def straight_observation(timestamp_ns, speed):
    return dict(ego_fut_preds=np.tile([0., 3.], (6, 6, 1)), SPEED=speed,
                command_near=4, local_command_xy=[0., 12.], timestamp_ns=timestamp_ns)


class CompatibilityTests(unittest.TestCase):
    def test_n1_python38_syntax_and_runtime_annotations(self):
        source = Path(track_n_vad.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source, feature_version=(3, 8))
        # The 3.8 grammar accepts both bitwise OR and subscripting builtins.
        for node in ast.walk(tree):
            self.assertNotIsInstance(node, ast.BitOr)
            if isinstance(node, ast.keyword):
                self.assertNotEqual(node.arg, "slots")
            if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                self.assertNotIn("annotations", [alias.name for alias in node.names])
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
                self.assertNotIn(node.value.id, ("list", "dict", "set", "tuple", "frozenset"))

    def test_n1_canonical_types_and_receipt_bytes(self):
        if sys.version_info >= (3, 10):
            from hegel_contingency import contracts, lattice, receipts
            self.assertIs(Command, contracts.Command)
            self.assertIs(PreventiveContract, lattice.PreventiveContract)
            self.assertIs(CommandReceipt, receipts.CommandReceipt)
            self.assertIs(PlannerAdapter, receipts.PlannerAdapter)
            self.assertIs(canonical_digest, receipts.canonical_digest)
        state = {"example": [None, True, 0, -0., "é"]}
        command = Command(.75, -0., 0.)
        receipt = CommandReceipt.create(command, command, command, command, "base", "BYPASSED",
                                        causal_state=state)
        self.assertEqual(receipt.trace_digest,
                         "f3c4db5c7abf8f6e50407202c71c181c1c209c1e5d9c7f3afdeebf513e04d197")
        receipt.verify_trace(causal_state=state)


class TrajectoryTests(unittest.TestCase):
    def test_axes_and_steering_signs(self):
        for x, sign in ((0., 0), (-1., -1), (1., 1)):
            local = vad_xy_to_carla_local([x, 4.])
            np.testing.assert_array_equal(local, [4., x])
            np.testing.assert_array_equal(carla_local_to_vad_xy(local), [x, 4.])
            wp = np.arange(1, 7)[:, None] * [x, 4.]
            steer, _, _, meta = VadPIDController().control_pid(wp, 3., [x * 4, 16.])
            self.assertEqual(meta["angle"], np.degrees(np.pi / 2 - np.arctan2(4., x)) / 90)
            self.assertEqual(np.sign(steer), sign)
        coords = observation()["ego_fut_preds"]
        np.testing.assert_array_equal(carla_local_to_vad_xy(vad_xy_to_carla_local(coords)), coords)
        for bad in (2., [1., 2., 3.], [[np.nan, 0.]]):
            with self.assertRaises(ValueError):
                vad_xy_to_carla_local(bad)

    def test_route_and_accumulation_preserve_model_precision(self):
        steps = observation()["ego_fut_preds"]
        plans = np.cumsum(steps, axis=1)
        for command, index in ((-99, 3), (-1, 3), *enumerate(range(6), 1)):
            self.assertEqual(select_vad_command_index(np.int64(command)), index)
            wp = select_vad_trajectory(steps, command)
            self.assertEqual(wp.dtype, steps.dtype)
            self.assertEqual(wp.tobytes(), plans[index].tobytes())
        for bad in (True, np.bool_(True), 0, 7, 1.5, -1., "2", None):
            with self.subTest(command=bad), self.assertRaises(ValueError):
                select_vad_command_index(bad)

    def test_spacing_and_five_pairs_exclude_ego_to_first_waypoint(self):
        self.assertEqual(VAD_DT, .5)
        self.assertEqual(VAD_WAYPOINT_TIMES, (.5, 1., 1.5, 2., 2.5, 3.))
        wp = np.cumsum([[0., 20.], [3., 4.], [0., 0.], [0., 1.], [-3., 4.], [0., 4.]], axis=0)
        self.assertAlmostEqual(vad_desired_speed(wp), (5 + 0 + 1 + 5 + 4) / (.5 * 5))
        unsigned = np.array([[6-i, 2*i] for i in range(6)], dtype=np.uint8)
        self.assertAlmostEqual(vad_desired_speed(unsigned), 2 * np.sqrt(5))

    def test_n2_negative_standstill_waypoints_preserved_like_upstream(self):
        obs = observation()
        steps = obs["ego_fut_preds"]
        expected = np.cumsum(steps, axis=1)[3]
        steps[5, 2, 1] = -.01
        np.testing.assert_array_equal(select_vad_trajectory(steps, 4), expected)
        self.assertEqual(VadContingencyAdapter().propose(obs),
                         VadContingencyAdapter().propose(observation()))
        # Live VAD can emit tiny negative y jitter at standstill; upstream PID accepts finite (6, 2).
        wp6 = select_vad_trajectory(steps, 6)
        np.testing.assert_array_equal(wp6, np.cumsum(steps, axis=1)[5])
        mod = modulate_vad_trajectory(wp6, delta_v=2., lateral=0., duration_fraction=1.)
        self.assertTrue(np.isfinite(mod).all())
        steps[5, :, 1] = np.finfo(steps.dtype).max
        np.testing.assert_array_equal(select_vad_trajectory(steps, 4), expected)

    def test_bad_predictions_and_nonfinite_waypoints_are_rejected_before_pid(self):
        steps = observation()["ego_fut_preds"]
        for bad in (np.nan, np.inf):
            broken = steps.copy()
            broken[5, 2, 1] = bad  # Every raw prediction must still be finite.
            with self.assertRaises(ValueError):
                select_vad_trajectory(broken, 1)
        with self.assertRaises(ValueError):
            select_vad_trajectory(steps[0], 1)
        with self.assertRaises(ValueError):
            select_vad_trajectory(np.full_like(steps, np.finfo(np.float32).max), 1)
        for bad in (steps, steps[0, :-1], np.full((6, 2), np.inf)):
            with self.assertRaises(ValueError):
                modulate_vad_trajectory(bad, GRID[0])
            with self.assertRaises(ValueError):
                VadPIDController().control_pid(bad, 4., [0., 12.])

    def test_base_preserves_every_bit(self):
        wp = select_vad_trajectory(observation()["ego_fut_preds"], 1)
        wp[0, 0] = -0.
        for contract in (None, PreventiveContract(BASE, 0., 0., 1.)):
            result = modulate_vad_trajectory(wp, contract)
            self.assertEqual(result.dtype, wp.dtype)
            self.assertEqual(result.tobytes(), wp.tobytes())

    def test_integrated_speed_and_quintic_offset(self):
        wp = np.cumsum(np.tile([0., 2.], (6, 1)), axis=0)
        before = wp.copy()
        plan = modulate_vad_trajectory(wp, delta_v=2., lateral=.4, duration_fraction=.5)
        # At t=1.5 the integrated loss is 2 * 1.5 / 2. Thereafter speed is 2 m/s.
        np.testing.assert_allclose(plan[2:, 1], [4.5, 5.5, 6.5, 7.5])
        np.testing.assert_allclose(plan[:, 0], .4 * np.array([17/81, 64/81, 1, 1, 1, 1]))
        self.assertLess(vad_desired_speed(plan), vad_desired_speed(wp))
        np.testing.assert_array_equal(wp, before)
        np.testing.assert_array_equal(modulate_vad_trajectory(wp, CHANGE),
                                      modulate_vad_trajectory(wp, delta_v=1., lateral=.4,
                                                              duration_fraction=.6))
        for contract in GRID[1:]:
            result = modulate_vad_trajectory(wp, contract)
            self.assertAlmostEqual(result[-1, 0], contract.lateral)
            self.assertLess(vad_desired_speed(result), 4.)
            self.assertTrue(np.all(np.diff(result[:, 1], prepend=0.) >= 0.))
        stopped = modulate_vad_trajectory(wp, delta_v=100., duration_fraction=.1)
        self.assertEqual(vad_desired_speed(stopped), 0.)
        for bad in (dict(delta_v=-1.), dict(lateral=np.inf), dict(duration_fraction=0.),
                    dict(contract=CHANGE, lateral=.5)):
            with self.assertRaises(ValueError):
                modulate_vad_trajectory(wp, **bad)


class PIDTests(unittest.TestCase):
    def test_upstream_history_and_aim_selection(self):
        # Captured from vad_pid_controller_ref.py on a single controller.
        wp = np.cumsum([[.05, 1.2], [.15, 1.4], [.3, 1.55], [.15, 1.6],
                        [0., 1.4], [-.1, 1.25]], axis=0)
        pid = VadPIDController()
        for speed, target, expected in (
                (2.8, [12., 20.], (.05223462609057185, .5959292088196698, 0)),
                (2.83, [0., 12.], (-.013745954234361013, .31767810175780986, 0)),
                (3.3, [-9., 5.], (-.7228101793745015, 0., 1)),
                (2.7, [2., 9.], (.24360538522991318, .75, 0))):
            steer, throttle, brake, meta = pid.control_pid(wp, np.float64(speed), target)
            np.testing.assert_allclose((steer, throttle, brake), expected, atol=1e-14, rtol=0)
            self.assertAlmostEqual(meta["desired_speed"], 2.8991150451259324)
            self.assertEqual(meta["aim"], tuple(wp[1]))
            self.assertEqual(meta["wp_4"], tuple(wp[3]))

    def test_tied_midpoints_and_40_sample_windows(self):
        pid = VadPIDController()
        wp = np.cumsum(np.tile([0., 2.], (6, 1)), axis=0)
        expected = {0: (.534375, .75), 1: (.39375, .628125),
                    38: (.740625, .6859375), 39: (.75, .6875), 40: (.75, .6875)}
        for tick in range(41):
            steer, throttle, _, meta = pid.control_pid(wp, 3.875, [4., 4.])
            self.assertEqual(meta["aim"], (0., 2.))
            if tick in expected:
                self.assertEqual((steer, throttle), expected[tick])
        self.assertEqual(windows(pid), ((.5,) * 40, (.125,) * 40))

    def test_float32_accumulation_uses_upstream_order(self):
        wp = np.cumsum(np.array([[.05, 1.2], [.15, 1.4], [.3, 1.55], [.15, 1.6],
                                 [0., 1.4], [-.1, 1.25]], dtype=np.float32), axis=0)
        expected = 0
        for i in range(5):
            expected += np.linalg.norm(wp[i+1] - wp[i]) * 2.0 / 5
        _, _, _, meta = VadPIDController().control_pid(wp, 2.8, [12., 20.])
        self.assertEqual(meta["desired_speed"], float(expected))

    def test_zero_desired_speed_and_agent_postprocessing(self):
        with np.errstate(all="raise"):
            pid = VadPIDController(brake_speed=0.)
            _, throttle, brake, meta = pid.control_pid(np.zeros((6, 2)), 0., [0., 5.])
        self.assertEqual((throttle, brake, meta["desired_speed"]), (0., 1., 0.))
        for raw, expected in (
                ((-2., -.25, .049), Command(0., -1., 0.)),
                ((2., 0., .05), Command(0., 1., .05)),
                ((.25, .2, .2), Command(.2, .25, .2)),
                ((0., .21, .2), Command(.21, 0., 0.)),
                ((0., 2., 1.5), Command(.75, 0., 0.)),
                ((0., 0., 2.), Command(0., 0., 1.))):
            self.assertEqual(postprocess_vad_control(*raw), expected)


class ObservationTests(unittest.TestCase):
    def test_sensor_and_speedometer_packets(self):
        obs = observation()
        for name in ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
                     "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"):
            obs[name] = (17, np.zeros((2, 3, 4), dtype=np.uint8))
        obs.update(IMU=(17, np.zeros(7)), GPS=(17, np.zeros(3)), SPEED=(17, {"speed": 3.9}))
        self.assertEqual(VadContingencyAdapter().propose(obs),
                         VadContingencyAdapter().propose(observation()))

    def test_hidden_fields_anywhere_and_undeclared_channels(self):
        adapter = VadContingencyAdapter()
        before = adapter.controller_memory_digest
        for key in ("actors", "actor_list", "world", "ground_truth", "hidden_actors",
                    "metric_info", "scenario_actors", "oracle_ego", "future_pose",
                    "bev", "custom"):
            nested = {key: 1}
            for extra in (nested, {"SPEED": (0, {"speed": 4., **nested})},
                          {"CAM_BACK": (0, [[nested]])}, {"IMU": np.array([nested], object)},
                          {"GPS": np.zeros(1, dtype=[(key, float)])},
                          {"CAM_FRONT": np.zeros(1, dtype=np.dtype(float, metadata=nested))},
                          {"ego_fut_preds": nested}, {"local_command_xy": [1., nested]}):
                with self.subTest(key=key, field=next(iter(extra))), self.assertRaises(ValueError):
                    adapter.propose({**observation(), **extra})
        self.assertEqual(adapter.controller_memory_digest, before)

    def test_malformed_pid_inputs(self):
        for extra in ({"SPEED": -1.}, {"SPEED": np.nan}, {"SPEED": {"speed": [3.]}},
                      {"timestamp_ns": -1}, {"timestamp_ns": .5}, {"command_near": False},
                      {"local_command_xy": [np.inf, 0.]}, {"local_command_xy": [[1., 2.]]}):
            with self.assertRaises(ValueError):
                validate_vad_observation({**observation(), **extra})
        with self.assertRaises(ValueError):
            validate_vad_observation({})


class AdapterTests(unittest.TestCase):
    def test_disabled_and_base_ignore_contracts_and_match_zero_modulation(self):
        base = VadContingencyAdapter(mode="base")
        disabled = VadContingencyAdapter(mode="disabled_wrapper")
        active = VadContingencyAdapter()
        for tick in range(12):
            obs = observation(tick)
            expected = base.apply_feedback(base.propose(obs, CHANGE))
            for planner, contract in ((disabled, CHANGE), (active, GRID[0])):
                offered = planner.propose(obs, contract)
                self.assertEqual(planner.apply_feedback(offered), expected)
                self.assertEqual(planner.controller_memory_digest, base.controller_memory_digest)

    def test_propose_forks_one_history_and_commits_modulated_pid_only(self):
        adapter = VadContingencyAdapter()
        self.assertIsInstance(adapter, PlannerAdapter)
        adapter.apply_feedback(adapter.propose(observation()))
        obs = observation(1)
        wp, speed, target = validate_vad_observation(obs)
        contract = replace(CHANGE, lateral=np.float32(.4), delta_v=np.float64(1.))
        base, proposed = deepcopy(adapter.pidcontroller), deepcopy(adapter.pidcontroller)
        expected_base = postprocess_vad_control(*base.control_pid(wp, speed, target)[:3])
        plan = modulate_vad_trajectory(wp, contract)
        expected = postprocess_vad_control(*proposed.control_pid(plan, speed, target)[:3])
        before = adapter.controller_memory_digest
        offered = adapter.propose(obs, contract)
        self.assertEqual(adapter.controller_memory_digest, before)
        self.assertEqual((adapter.pending_base, offered), (expected_base, expected))
        self.assertNotEqual(expected_base, offered)
        receipt = adapter.apply_feedback(offered)
        self.assertIsInstance(receipt, CommandReceipt)
        self.assertEqual(receipt.u_base, expected_base)
        self.assertEqual(receipt.u_proposed, receipt.u_selected)
        self.assertEqual(receipt.u_applied, offered)
        self.assertEqual(receipt.guard_state, "ACTIVE")
        self.assertEqual(windows(adapter.pidcontroller), windows(proposed))
        self.assertNotEqual(windows(adapter.pidcontroller), windows(base))
        receipt.verify_trace(causal_state=adapter.last_causal_state)
        with self.assertRaises(AssertionError):
            receipt.verify_trace(causal_state={**adapter.last_causal_state,
                                               "controller_memory_digest": before})

    def test_four_distinct_controls_and_delayed_steer(self):
        adapter = VadContingencyAdapter()
        offered = adapter.propose(observation(), CHANGE)
        base, selected = adapter.pending_base, Command(0., .2, .1)
        override = Command(0., -.6, .88, hand_brake=True)
        previous = windows(adapter.pidcontroller)
        receipt = adapter.apply_feedback(override, u_selected=selected)
        commands = receipt.u_base, receipt.u_proposed, receipt.u_selected, receipt.u_applied
        self.assertEqual(commands, (base, offered, selected, override))
        self.assertEqual(len({base, offered, selected, override}), 4)
        self.assertEqual(windows(adapter.pidcontroller), previous)
        self.assertEqual(adapter.prev_control, override)
        self.assertEqual(adapter.prev_control_cache, [override])
        for i in range(1, 10):
            self.assertEqual(adapter.ego_lcf_feat_8, 0.)
            adapter.apply_feedback(adapter.propose(observation(i)))
        self.assertEqual(adapter.ego_lcf_feat_8, override.steer)
        adapter.apply_feedback(adapter.propose(observation(10)))
        self.assertNotIn(override, adapter.prev_control_cache)
        self.assertEqual(len(adapter.prev_control_cache), 10)

    def test_n3_rear_veto_commits_executed_unsaturated_base(self):
        adapter = VadContingencyAdapter()
        adapter.apply_feedback(adapter.propose(observation()))
        direct = deepcopy(adapter.pidcontroller)
        direct.control_pid(*validate_vad_observation(observation(1)))
        proposed = adapter.propose(observation(1), CHANGE)
        base = adapter.pending_base
        self.assertLess(base.throttle, .75)
        receipt = adapter.apply_feedback(base, u_selected=base,
                                         arbitration_reason="rear_gap_reject")
        self.assertNotEqual(proposed, base)
        self.assertEqual(receipt.u_applied, receipt.u_base)
        self.assertEqual(receipt.arbitration_reason, "rear_gap_reject")
        self.assertEqual(windows(adapter.pidcontroller), windows(direct))

    def test_n3_saturated_rejection_freezes_pid_despite_identical_commands(self):
        for feedback in (dict(arbitration_reason="rear_gap_reject"),
                         dict(arbitration_reason="side_blocked"),
                         dict(arbitration_reason="physical_fallback", used_proposed=True),
                         dict(arbitration_reason="physical_overridden"),
                         dict(used_proposed=False)):
            with self.subTest(feedback=feedback):
                adapter = VadContingencyAdapter()
                before = windows(adapter.pidcontroller)
                proposal = adapter.propose(straight_observation(0, 5.),
                                           PreventiveContract("slow", 1., 0., .6))
                self.assertEqual(proposal, adapter.pending_base)
                self.assertEqual(proposal.throttle, .75)
                base = adapter.pending_base
                receipt = adapter.apply_feedback(base, u_selected=base, **feedback)
                self.assertEqual(windows(adapter.pidcontroller), before)
                self.assertEqual(adapter.pidcontroller.speed_controller._max, 0.)
                self.assertEqual(adapter.prev_control_cache, [base])
                receipt.verify_trace(causal_state=adapter.last_causal_state)
                following = adapter.propose(straight_observation(50_000_000, 5.95))
                self.assertAlmostEqual(following.throttle, .300625, places=12)

    def test_n3_accepted_saturated_proposal_retains_modulated_history(self):
        for reason in (None, "side_unblocked", "no_override"):
            with self.subTest(reason=reason):
                adapter = VadContingencyAdapter()
                proposal = adapter.propose(straight_observation(0, 5.),
                                           PreventiveContract("slow", 1., 0., .6))
                self.assertEqual(proposal, adapter.pending_base)
                adapter.apply_feedback(applied_control=proposal, used_proposed=True,
                                       arbitration_reason=reason)
                following = adapter.propose(straight_observation(50_000_000, 5.95))
                self.assertAlmostEqual(following.throttle, .13524318706709476, places=12)

    def test_n4_backward_and_duplicate_timestamps_require_reset(self):
        adapter = VadContingencyAdapter()
        late = straight_observation(2_000_000_000, 5.)
        early = straight_observation(50_000_000, 5.95)
        proposal = adapter.propose(late)
        with self.assertRaises(ValueError):
            adapter.apply_feedback(proposal, arbitration_reason="")
        self.assertEqual(adapter._last_timestamp_ns, -1)
        adapter.apply_feedback(u_applied=proposal)
        before = adapter.controller_memory_digest
        for obs in (early, late):
            with self.assertRaisesRegex(ValueError, "^nonmonotone timestamp_ns$"):
                adapter.propose(obs)
            self.assertEqual(adapter.controller_memory_digest, before)
        adapter.reset("next")
        self.assertAlmostEqual(adapter.propose(early).throttle, .300625, places=12)

    def test_feedback_protocol_and_episode_reset(self):
        with self.assertRaises(ValueError):
            VadContingencyAdapter(mode="unknown")
        adapter = VadContingencyAdapter()
        initial = adapter.controller_memory_digest
        with self.assertRaises(ValueError):
            adapter.apply_feedback(Command(0., 0., 0.))
        proposal = adapter.propose(observation())
        with self.assertRaises(ValueError):
            adapter.propose(observation(1))
        with self.assertRaises(ValueError):
            adapter.apply_feedback(None)
        with self.assertRaises(ValueError):
            adapter.apply_feedback(proposal, arbitration_reason="")
        self.assertEqual(adapter.controller_memory_digest, initial)
        adapter.apply_feedback(proposal)
        self.assertNotEqual(adapter.controller_memory_digest, initial)
        with self.assertRaises(ValueError):
            adapter.apply_feedback(proposal)
        adapter.propose(observation(1))
        adapter.reset("next")
        self.assertEqual(adapter.controller_memory_digest, initial)
        self.assertIsNone(adapter.last_receipt)
        self.assertEqual(adapter.propose(observation()), proposal)

    def test_digest_covers_both_windows_prev_control_and_fifo_order(self):
        adapter = VadContingencyAdapter()
        adapter.apply_feedback(adapter.propose(observation()))
        adapter.apply_feedback(adapter.propose(observation(1), CHANGE))
        before = adapter.controller_memory_digest
        for pid in (adapter.pidcontroller.turn_controller, adapter.pidcontroller.speed_controller):
            pid._window[0] = .1
            self.assertNotEqual(adapter.controller_memory_digest, before)
            pid._window[0] = np.float32(0.)
            self.assertNotEqual(adapter.controller_memory_digest, before)
            pid._window[0] = 0
        adapter.prev_control_cache.reverse()
        self.assertNotEqual(adapter.controller_memory_digest, before)
        adapter.prev_control_cache.reverse()
        self.assertEqual(adapter.controller_memory_digest, before)
        adapter.agent.prev_control = replace(adapter.prev_control, reverse=True)
        self.assertNotEqual(adapter.controller_memory_digest, before)

    def test_duck_typed_agent_preserves_native_controls_and_model(self):
        class NativeControl(SimpleNamespace):
            def __setattr__(self, name, value):
                if name in ("steer", "brake", "throttle"):
                    value = float(np.float32(value))
                super().__setattr__(name, value)

        class Agent:
            def __deepcopy__(self, memo):
                raise AssertionError("the model must remain untouched")

        agent = Agent()
        agent.pidcontroller = pid = VadPIDController()
        agent.prev_control = initial = NativeControl(**asdict(Command(0., 0., 0.)))
        agent.prev_control_cache = cache = []
        adapter = VadContingencyAdapter(agent, mode="disabled_wrapper")
        original = windows(pid)
        command = adapter.propose(observation(), CHANGE)
        self.assertIs(agent.prev_control, initial)
        self.assertEqual(cache, [])
        self.assertEqual(windows(pid), original)
        self.assertEqual(command.steer, float(np.float32(command.steer)))
        adapter.apply_feedback(command)
        self.assertNotEqual(windows(pid), original)
        self.assertIs(agent.prev_control, cache[0])
        self.assertEqual(cache[0].steer, command.steer)
        adapter.propose(observation(1))
        actual = Command(0., -.25, 1., True, True, True, -1)
        executed = NativeControl(**asdict(actual))
        receipt = adapter.apply_feedback(executed)
        self.assertEqual(receipt.u_applied, actual)
        executed.steer = .75
        self.assertIsInstance(agent.prev_control, NativeControl)
        self.assertIs(agent.prev_control, cache[1])
        self.assertEqual(vars(cache[1]), asdict(actual))
        self.assertEqual(vars(cache[0]), asdict(command))
        adapter.reset("new")
        self.assertEqual(cache, [])
        self.assertEqual(windows(pid), original)

        # A native float32 setter rounds the saturated value below the PID limit.
        pid.max_throttle = .7
        proposal = adapter.propose(straight_observation(0, 5.))
        self.assertLess(proposal.throttle, pid.max_throttle)
        adapter.apply_feedback(proposal, used_proposed=False)
        self.assertEqual(windows(pid), original)

    def test_day2_acceptance(self):
        checks = run_track_n_day2_acceptance()
        self.assertEqual(len(checks), 6)
        self.assertTrue(all(checks.values()), checks)


if __name__ == "__main__":
    unittest.main()
