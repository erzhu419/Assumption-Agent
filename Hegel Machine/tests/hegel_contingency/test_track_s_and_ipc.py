"""Offline Track S integrity checks, including an actual isolated policy process."""
import ast
from dataclasses import asdict
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hegel_contingency.boundary import displacement, minimum_rear_gap
from hegel_contingency.collision_log import CollisionLog
from hegel_contingency.contracts import Command, Observation, Packet, verify_prefix
from hegel_contingency.ipc_protocol import (
    SCHEMA_VERSION, WorkerProcessClient, decode_msg, encode_msg, make_packet_digest, make_step,
)
from hegel_contingency.receipts import (
    CommandReceipt, ContingencyExecutor, PlannerAdapter, TickReceipt, canonical_digest,
    verify_disabled_noop,
)
from hegel_contingency.track_s import (
    PolicyWorkerServer, TrackSContingencyExecutor, TrackSObservation, TrackSPlanner,
)


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src/hegel_contingency"
SCRIPTS = ROOT / "scripts/hegel_contingency"
WORKER = SCRIPTS / "track_s_worker.py"
EVALUATOR = SCRIPTS / "run_carla_8fixtures.py"
EGO = dict(speed_mps=12., accel_mps2=0., yaw_rad=0., lateral_offset_m=0.,
           speed_limit_mps=15., curvature_inv_m=0., red_light_stop_dist_m=None)
ROUTE = [[5., 0.], [10., 0.], [20., 0.]]
CUE = dict(kind="occluder", score=.75)
COMMANDS = ("u_base", "u_proposed", "u_selected", "u_applied")


def load_evaluator():
    spec = importlib.util.spec_from_file_location("run_carla_8fixtures", EVALUATOR)
    module = importlib.util.module_from_spec(spec)
    with patch.object(sys, "path", sys.path.copy()):
        spec.loader.exec_module(module)
    return module


def step(i=0, *, front=(), rear=(), side=(), cue=False, route=ROUTE, **ego):
    return make_step(i * 50_000_000, dict(EGO, **ego), list(front), list(rear), list(side),
                     route, [CUE] if cue else [])


def reset(mode="contingency", **config):
    return dict(cmd="reset", episode_id="test-" + mode, mode=mode, config=config)


def replay_steps(messages, mode="contingency"):
    server = PolicyWorkerServer()
    server.handle(reset(mode))
    result = []
    for msg in messages:
        pending = server.handle(msg)
        row = server.handle(dict(cmd="feedback", applied=pending["u_applied"]))
        observation = Observation(msg["decision_ns"], tuple(Packet(**p) for p in msg["packets"]))
        receipt = CommandReceipt(*(Command(**row[k]) for k in COMMANDS), row["arbitration_reason"],
                                 row["guard_state"], row["trace_digest"])
        result.append(TickReceipt(observation, receipt, row["controller_memory_digest"]))
    return result


class ProtocolTests(unittest.TestCase):
    def test_python38_and_import_boundary(self):
        for path in (SRC / "ipc_protocol.py", EVALUATOR):
            ast.parse(path.read_text(), filename=str(path), feature_version=(3, 8))
        for path in (SRC / "ipc_protocol.py", SRC / "track_s.py", WORKER):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    names = [a.name for a in node.names]
                    if isinstance(node, ast.ImportFrom) and node.module:
                        names.append(node.module)
                    self.assertNotIn("carla", [s.split(".")[0] for s in names], str(path))

    def test_canonical_json_lines(self):
        self.assertEqual(SCHEMA_VERSION, "hc-ipc/1")
        message = {"z": "line\nbreak", "a": [0., -0.]}
        line = encode_msg(message)
        self.assertEqual(line.count("\n"), 1)
        self.assertTrue(line.endswith("\n"))
        self.assertLess(line.index('"a"'), line.index('"z"'))
        self.assertEqual(decode_msg(line), message)
        self.assertEqual(make_packet_digest(message), make_packet_digest(dict(reversed(message.items()))))
        self.assertNotEqual(make_packet_digest(0.), make_packet_digest(-0.))
        with self.assertRaises(ValueError):
            encode_msg({"x": float("nan")})
        for invalid in ('{"x":NaN}', '{"x":Infinity}', '{"x":1e400}', '{"x":0,"x":1}', '[]', '{}{}'):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                decode_msg(invalid)

    def test_timeout_reaps_unresponsive_worker(self):
        # Python reading a script from stdin waits for EOF and never answers the RPC.
        with WorkerProcessClient(sys.executable, "-") as client:
            with self.assertRaises(TimeoutError):
                client.request(reset(), timeout=.05)
            self.assertIsNotNone(client.process.poll())
            with self.assertRaises(RuntimeError):
                client.request(reset())

    def test_subprocess_actual_feedback_reset_and_shutdown(self):
        with WorkerProcessClient(sys.executable, str(WORKER), timeout=10.) as client:
            self.assertEqual(client.request(reset("base"))["schema"], SCHEMA_VERSION)
            with self.assertRaises(RuntimeError):
                client.request(dict(step(), hidden_actors=[]))
            first = client.request(step())
            applied = asdict(Command(0., -.125, .75))
            self.assertNotEqual(first["u_selected"], applied)
            final = client.request(dict(cmd="feedback", applied=applied))
            self.assertEqual(final["u_selected"], first["u_selected"])
            self.assertEqual(final["u_applied"], applied)
            for key in ("controller_memory_digest", "trace_digest"):
                self.assertNotEqual(first[key], final[key])
            second = client.request(step(1))
            self.assertEqual(second["controller_memory_digest"], final["controller_memory_digest"])
            client.request(dict(cmd="feedback", applied=second["u_selected"]))
            client.request(reset("base"))
            self.assertEqual(client.request(step()), first)
            unmodified = client.request(dict(cmd="feedback", applied=first["u_selected"]))
            self.assertNotEqual(unmodified["controller_memory_digest"], final["controller_memory_digest"])
            self.assertTrue(client.request({"cmd": "shutdown"})["ok"])
        self.assertEqual(client.process.returncode, 0)

    def test_closed_observation_schema_and_causal_clock(self):
        server = PolicyWorkerServer()
        server.handle(reset())
        future = step()
        future["packets"][0]["arrival_ns"] += 1
        tampered = step()
        tampered["ego"]["speed_mps"] += 1
        for bad in (future, tampered, dict(step(), terminal_score=1), step(launch_frame=123),
                    step(front=[dict(gap_m=5., speed_mps=0., hidden=True)])):
            with self.subTest(bad=bad), self.assertRaises((ValueError, TypeError)):
                server.handle(bad)
        pending = server.handle(step())
        with self.assertRaises(ValueError):
            server.handle(step(1))
        feedback = dict(cmd="feedback", applied=pending["u_selected"])
        server.handle(feedback)
        for bad in (feedback, step()):
            with self.assertRaises(ValueError):
                server.handle(bad)


class TrackSTests(unittest.TestCase):
    def test_failure_destroys_actors_and_restores_world_settings(self):
        evaluator = load_evaluator()
        h = evaluator.Harness.__new__(evaluator.Harness)
        h.world, h.api, h.path, h.sign, h.runs = Mock(), Mock(), [], 1, []
        h.args = SimpleNamespace(worker_python=sys.executable)
        previous, active = SimpleNamespace(synchronous_mode=False), SimpleNamespace()
        h.world.get_settings.side_effect = [previous, active]
        ego, sensor = Mock(), Mock()
        with patch.object(evaluator.Episode, "spawn"), self.assertRaisesRegex(ValueError, "failure"):
            with h.episode("cleanup") as episode:
                episode.actors["ego"] = ego
                episode.sensor = sensor
                episode.log.drain = Mock()
                self.assertTrue(active.synchronous_mode)
                self.assertEqual(active.fixed_delta_seconds, .05)
                raise ValueError("injected failure")
        sensor.stop.assert_called_once()
        sensor.destroy.assert_called_once()
        ego.destroy.assert_called_once()
        h.world.apply_settings.assert_called_with(previous)

    def test_controller_updates_only_from_actual_control(self):
        planner = TrackSPlanner()
        self.assertIsInstance(planner, PlannerAdapter)
        self.assertIsInstance(TrackSContingencyExecutor(mode="contingency"), ContingencyExecutor)
        before = planner.controller_memory_digest
        requested = planner.propose(TrackSObservation.from_step(step()))
        self.assertEqual(planner.controller_memory_digest, before)
        actual = Command(0., .1, .5)
        self.assertNotEqual(requested, actual)
        planner.apply_feedback(actual)
        self.assertEqual(planner.memory.last_applied, actual)
        self.assertEqual(planner.memory.tick_count, 1)
        self.assertEqual(planner.controller_memory_digest, canonical_digest(asdict(planner.memory)))
        planner.reset("new")
        self.assertEqual(planner.controller_memory_digest, before)

    def test_base_speed_constraints_and_route(self):
        def propose(**inputs):
            return TrackSPlanner().propose(TrackSObservation.from_step(step(**inputs)))

        self.assertGreater(propose().throttle, 0.)
        for case in (dict(speed_limit_mps=5.), dict(curvature_inv_m=.2),
                     dict(red_light_stop_dist_m=4.), dict(front=[dict(gap_m=5., speed_mps=0.)])):
            with self.subTest(case=case):
                self.assertGreater(propose(**case).brake, 0.)
        self.assertGreater(propose(route=[[5., 2.], [10., 3.]]).steer, 0.)
        self.assertLess(propose(route=[[5., -2.], [10., -3.]]).steer, 0.)

    def test_recovery_ramps_actual_steering_and_yields_to_physical_veto(self):
        server = PolicyWorkerServer()
        server.handle(reset(defensive_offset_m=.3))
        active = server.handle(step(cue=True))
        self.assertGreater(active["u_selected"]["steer"], 0.)
        server.handle(dict(cmd="feedback", applied=dict(active["u_selected"], steer=.4)))
        recovery = server.handle(step(1))
        self.assertAlmostEqual(recovery["u_selected"]["steer"], .3)
        server.handle(dict(cmd="feedback", applied=recovery["u_selected"]))
        blocked = server.handle(step(2, cue=True, rear=[dict(gap_m=8., speed_mps=12.)]))
        self.assertFalse(blocked["rear_feasible"])
        self.assertEqual(blocked["u_selected"], blocked["u_base"])

    def test_f01_chain_uses_pre_contact_frame_and_distinct_pairs(self):
        evaluator = load_evaluator()
        rear = dict(actor_id=1, other_actor_id=2, frame=5)
        front = dict(actor_id=1, other_actor_id=3, frame=7)
        snapshots = [dict(frame=i, actors=[dict(actor_id=1, vx=v, vy=0., vz=0.)])
                     for i, v in [(4, .03), (5, 3.), (6, 2.), (7, 0.)]]
        # Callback arrival order may differ from contact order.
        run = dict(actors=dict(ego=1, rear=2, lead=3), snapshots=snapshots, collisions=[front, rear])
        chain = evaluator.stationary_chain(run)
        self.assertTrue(chain["would_drop"])
        self.assertAlmostEqual(chain["pre_impact_speed_mps"], .03)
        for bad in (dict(run, snapshots=snapshots[1:]), dict(run, collisions=[rear, rear]),
                    dict(run, collisions=[rear, dict(front, frame=3)])):
            with self.assertRaises(AssertionError):
                evaluator.stationary_chain(bad)

    def test_python38_collision_log_matches_frozen_recorder(self):
        reference = CollisionLog("test")
        evaluator = load_evaluator().CollisionLog("test")
        impulse = SimpleNamespace(x=12., y=-4., z=.5)
        for frame, other in ((8, 2), (9, 3), (8, 2), (7, None)):
            event = SimpleNamespace(frame=frame, timestamp=frame * .05,
                                    actor=SimpleNamespace(id=1), normal_impulse=impulse,
                                    other_actor=None if other is None else SimpleNamespace(id=other))
            reference(event)
            evaluator(event)
        impulse.x = 0.
        self.assertEqual(evaluator.snapshot(), [asdict(row) for row in reference.snapshot()])

    def test_f02_disabled_wrapper_is_identical_including_memory(self):
        inputs = [step(i, speed_mps=10. + .15 * i, cue=10 <= i < 20) for i in range(40)]
        base = replay_steps(inputs, "base")
        disabled = replay_steps(inputs, "disabled_wrapper")
        verify_disabled_noop(base, disabled)
        self.assertEqual(base, disabled)
        self.assertEqual(len({t.controller_memory_digest for t in base}), 40)
        for tick in disabled:
            self.assertEqual(tick.receipt.guard_state, "BYPASSED")
            for key in COMMANDS:
                self.assertEqual(getattr(tick.receipt, key), tick.receipt.u_base)

    def test_f03_prefix_before_suffix_and_terminal_metadata_change(self):
        def run(raw):
            inputs = (step(i, **features) for i, features in enumerate(raw["frames"]))
            return [t.as_tick() for t in replay_steps(inputs)]

        prefix = [dict(speed_mps=12. - .05 * i) for i in range(25)]
        left = dict(frames=prefix + [{}], terminal="clear")
        right = dict(frames=prefix + [dict(cue=True), {}], terminal="contact")
        verify_prefix(run, left, right, through=24)
        with self.assertRaises(ValueError):
            verify_prefix(run, left, right, through=25)

    def test_f04_rear_and_side_substitution_binds_only_rear_constraint(self):
        def decide(**tracks):
            server = PolicyWorkerServer()
            server.handle(reset())
            van = dict(kind="occluder", gap_m=22., speed_mps=0., lateral_m=3.4)
            return server.handle(step(cue=True, front=[van], **tracks))

        clear = decide()
        side = decide(side=[dict(gap_m=1., speed_mps=0., lateral_m=3.)])
        tight = decide(rear=[dict(gap_m=g, speed_mps=12.) for g in (35., 8.)])
        self.assertEqual(clear["front_prior_score"], .75)
        for changed in (side, tight):
            self.assertEqual(clear["front_prior_score"].hex(), changed["front_prior_score"].hex())
        self.assertTrue(clear["rear_feasible"])
        self.assertIsNone(clear["rear_min_gap_m"])
        self.assertFalse(tight["rear_feasible"])
        self.assertEqual(clear["u_proposed"], tight["u_proposed"])
        self.assertGreater(clear["u_applied"]["brake"], tight["u_applied"]["brake"])

    def test_f05_occluded_actor_excluded_until_reveal(self):
        evaluator = load_evaluator()
        van = (11, "front", dict(kind="occluder", gap_m=18., speed_mps=0.))
        person = (12, "front", dict(kind="pedestrian", gap_m=21., speed_mps=1.5))

        def twin(actors):
            return [evaluator.observable_step(i * 50_000_000, EGO, ROUTE, actors,
                                              lambda actor_id: actor_id == 11 or i >= 6)
                    for i in range(7)]

        present, absent = twin([van, person]), twin([van])
        self.assertEqual(present[:6], absent[:6])
        self.assertNotEqual(present[6]["visible_front_tracks"], absent[6]["visible_front_tracks"])
        left, right = replay_steps(present), replay_steps(absent)
        self.assertEqual(left[:6], right[:6])
        self.assertNotEqual(left[6].receipt.trace_digest, right[6].receipt.trace_digest)

    def test_f06_onset_and_visibility_evidence(self):
        verify = load_evaluator().verify_timelines
        fixed = dict(construction_frame=10, origin_frame=40, launch_frame=70, first_los_frame=75,
                     first_actuation_frame=82, clearance_frame=115, skipped=False, timeout=False)
        native = dict(fixed, launch_frame=66, launch_distance_m=21.9)
        verify(dict(native_distance=native, fixed_time=fixed))
        for change in (dict(launch_frame=69), dict(first_los_frame=60), dict(skipped=True),
                       dict(timeout=True), dict(first_actuation_frame=None)):
            with self.subTest(change=change), self.assertRaises(AssertionError):
                verify(dict(native_distance=native, fixed_time=dict(fixed, **change)))
        with self.assertRaises(AssertionError):
            verify(dict(native_distance=dict(native, launch_distance_m=22.), fixed_time=fixed))

    def test_f07_reaction_requires_measured_deceleration(self):
        measure = load_evaluator().measure_pulse
        history = [dict(tick=i, speed_mps=7., ego_brake=.65 if i >= 0 else 0.,
                        brake=.4 if i >= 5 else 0., decel_mps2=0.) for i in range(-40, 30)]
        with self.assertRaises(AssertionError):
            measure(history)
        history[45]["decel_mps2"] = .51
        history[46]["decel_mps2"] = 3.2
        result = measure(history)
        self.assertAlmostEqual(result["rho_f_est"], .3)
        self.assertEqual(result["b_f_est"], 3.2)
        history[39]["decel_mps2"] = 1.
        with self.assertRaises(AssertionError):
            measure(history)

    def test_f08_full_horizon_rejection_and_loose_control(self):
        # The 8.555 m at 2 s reference uses the original 18 m gap in test_boundary.py.
        cases = ((10., (12., 8., .2), (12., 4., 1.), -.6, -8.6, 4.),
                 (18., (13., 6., .3), (14., 5., 1.3), 8.555, -1.816666666666667, 4.1))
        for gap, (ve, be, re), (vf, bf, rf), at_two, expected, when in cases:
            with self.subTest(gap=gap):
                self.assertAlmostEqual(gap + displacement(ve, 2, be, re)
                                       - displacement(vf, 2, bf, rf), at_two)
                minimum, t = minimum_rear_gap(gap, (ve, be, re), (vf, bf, rf))
                self.assertAlmostEqual(minimum, expected)
                self.assertAlmostEqual(t, when)
                for distance in (gap, 35.):
                    server = PolicyWorkerServer()
                    server.handle(reset(ego_brake_mps2=be, ego_delay_s=re,
                                        follower_brake_mps2=bf, follower_delay_s=rf))
                    rear = [dict(gap_m=distance, speed_mps=vf)]
                    decision = server.handle(step(speed_mps=ve, cue=True, rear=rear))
                    self.assertAlmostEqual(decision["rear_min_gap_m"], expected + distance - gap)
                    self.assertEqual(decision["rear_feasible"], distance == 35.)
                    proposed = decision["u_proposed"]["brake"]
                    self.assertGreater(proposed, 0.)
                    if distance == 35.:
                        self.assertEqual(decision["u_applied"]["brake"], proposed)
                    else:
                        self.assertLess(decision["u_applied"]["brake"], proposed)


if __name__ == "__main__":
    unittest.main()
