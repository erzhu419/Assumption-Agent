"""Offline Track S integrity checks, including an actual isolated policy process."""
import ast
from contextlib import contextmanager
from dataclasses import asdict
import importlib.util
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hegel_contingency.boundary import displacement, minimum_rear_gap
from hegel_contingency.collision_log import CollisionLog
from hegel_contingency.contracts import Command, Observation, Packet, verify_prefix
from hegel_contingency.guard import ManeuverPhase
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

    def test_worker_receives_only_minimal_environment(self):
        with patch.dict("os.environ", PYTHONPATH="/evaluator", PYTHONHOME="/evaluator",
                        EVALUATOR_ONLY="private"), \
                patch("hegel_contingency.ipc_protocol.subprocess.Popen", wraps=subprocess.Popen) as launch:
            with WorkerProcessClient(sys.executable) as client:
                self.assertTrue(client.request(reset())["ok"])
        self.assertEqual(launch.call_args.args[0][1:4], ["-I", "-B", "-u"])
        env = launch.call_args.kwargs["env"]
        self.assertNotIn("PYTHONPATH", env)
        self.assertNotIn("PYTHONHOME", env)
        self.assertLessEqual(set(env), {"PATH", "SYSTEMROOT"})

    def test_invalid_steps_never_reach_pipe(self):
        with WorkerProcessClient(sys.executable) as client:
            client.request(reset())
            first = client.request(step(1))
            client.request(dict(cmd="feedback", applied=first["u_selected"]))
            tampered = step(2)
            tampered["ego"]["speed_mps"] += 1.
            bad = [tampered, dict(step(2), hidden_actors=[]), step(1), step(-1),
                   dict(step(2), decision_ns=100_000_000.),
                   step(2, side=[dict(gap_m=1., speed_mps=0., hidden=True)])]
            for capture, arrival in ((-1, 90_000_000), (True, 100_000_000), (1, 90_000_000.),
                                     (80_000_000, 79_000_000), (1, 100_000_001),
                                     (1, 50_000_000), (50_000_000, 90_000_000)):
                msg = step(2)
                msg["packets"][0].update(capture_ns=capture, arrival_ns=arrival)
                bad.append(msg)
            with patch.object(client, "_exchange", wraps=client._exchange) as exchange:
                for msg in bad:
                    with self.subTest(msg=msg), self.assertRaises(ValueError):
                        client.request(msg)
                exchange.assert_not_called()
            # A distinct delayed capture arriving after the last decision is valid.
            delayed = step(2)
            delayed["packets"][0].update(capture_ns=1, arrival_ns=90_000_000)
            self.assertTrue(client.request(delayed)["ok"])

    def test_subprocess_actual_feedback_reset_and_shutdown(self):
        with WorkerProcessClient(sys.executable, str(WORKER), timeout=10.) as client:
            self.assertEqual(client.request(reset("base"))["schema"], SCHEMA_VERSION)
            for bad in (dict(step(), hidden_actors=[]),
                        dict(cmd="reset", episode_id="", mode="base", config={}),
                        dict(cmd="reset", episode_id="e1", mode="base", config={"x": float("nan")}),
                        dict(cmd="feedback", applied={"throttle": 2.}),
                        dict(cmd="shutdown", extra=1),
                        dict(cmd="evil")):
                with self.assertRaises(ValueError):
                    client.request(bad)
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

    def test_persistent_side_obstruction_never_selects_encroaching_steer(self):
        for sign in (1, -1):
            for replay_unsafe_feedback in (False, True):
                server = PolicyWorkerServer()
                server.handle(reset(defensive_offset_m=.3 * sign))
                side = [dict(gap_m=1., speed_mps=0., lateral_m=3. * sign)]
                for i in range(8):
                    route = [[10., 3. * sign]] if i == 0 else ROUTE
                    offer = server.handle(step(i, cue=i == 0, route=route, side=side))
                    selected = offer["u_selected"]
                    self.assertLessEqual(sign * selected["steer"], 0., (i, offer))
                    if i == 0:
                        self.assertEqual(offer["arbitration_reason"], "side_blocked")
                        self.assertGreater(sign * offer["u_base"]["steer"], 0.)
                    if i == 1 and replay_unsafe_feedback:
                        # Reproduce the original actuator history despite the new first veto.
                        self.assertAlmostEqual(sign * offer["u_base"]["steer"], -.023, places=3)
                        self.assertAlmostEqual(sign * offer["u_proposed"]["steer"], .171, places=3)
                        self.assertEqual(offer["arbitration_reason"], "side_blocked")
                        self.assertEqual(server.executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
                        self.assertEqual(selected, offer["u_base"])
                    actual = offer["u_base"] if i == 0 and replay_unsafe_feedback else selected
                    server.handle(dict(cmd="feedback", applied=actual))

    def test_recovery_checks_side_and_rear_without_front_cue_or_offset(self):
        for tracks, reason in ((dict(side=[dict(gap_m=1., speed_mps=0.)]), "side_blocked"),
                               (dict(rear=[dict(gap_m=8., speed_mps=12.)]), "rear_gap_reject")):
            server = PolicyWorkerServer()
            server.handle(reset())
            active = server.handle(step(cue=True))
            server.handle(dict(cmd="feedback", applied=dict(active["u_selected"], steer=.4)))
            first = server.handle(step(1))
            self.assertEqual(first["arbitration_reason"], "recovery_handoff")
            server.handle(dict(cmd="feedback", applied=first["u_selected"]))
            for i in (2, 3):
                offer = server.handle(step(i, **tracks))
                self.assertEqual(server.executor.machine.phase, ManeuverPhase.PHYSICAL_FALLBACK)
                self.assertEqual(offer["arbitration_reason"], reason)
                self.assertEqual(offer["u_selected"], offer["u_base"])
                server.handle(dict(cmd="feedback", applied=dict(offer["u_selected"], steer=.4)))
            cleared = server.handle(step(4))
            self.assertEqual(cleared["arbitration_reason"], "recovery_handoff")
            self.assertAlmostEqual(cleared["u_selected"]["steer"], .3)

    def test_f01_chain_uses_pre_contact_frame_and_distinct_pairs(self):
        evaluator = load_evaluator()
        rear = dict(actor_id=1, other_actor_id=2, frame=5)
        front = dict(actor_id=1, other_actor_id=3, frame=7)
        snapshots = [dict(frame=i, actors=[dict(actor_id=1, vx=v, vy=0., vz=0.)])
                     for i, v in [(4, .03), (5, 3.), (6, 2.), (7, 0.)]]
        # Callback arrival order may differ from contact order.
        run = dict(actors=dict(ego=1, rear=2, lead=3), snapshots=snapshots, collisions=[front, rear])
        chain = evaluator.stationary_chain(run)
        self.assertNotIn("would_drop", chain)
        self.assertTrue(chain["stopped_before_impact"])
        self.assertEqual(chain["official_filter_outcome"], "unobserved")
        self.assertAlmostEqual(chain["pre_impact_speed_mps"], .03)
        self.assertAlmostEqual(chain["contact_frame_speed_mps"], 3.)
        for bad in (dict(run, snapshots=snapshots[1:]), dict(run, snapshots=snapshots[:1]),
                    dict(run, collisions=[rear, rear]),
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

    def test_f02_reloads_each_paired_seed_and_checks_relative_collision_frames(self):
        evaluator = load_evaluator()

        def replay(drift):
            h = evaluator.Harness.__new__(evaluator.Harness)
            h.world, h.client, h.runs = Mock(), Mock(), []
            h.world.get_actors.return_value = []
            h.client.reload_world.return_value = h.world

            def make_episode(harness, run):
                index = len(harness.runs)
                origin = 100 * index
                run["actors"].update(ego=index, other=10 + index)
                run["collisions"].append(dict(frame=origin + 3 + (drift if index == 4 else 0),
                                              actor_id=index, other_actor_id=10 + index,
                                              normal_impulse=(1., 0., 0.)))
                ep = Mock(run=run)
                ep.drive.side_effect = lambda: run["decisions"].append(
                    dict(frame=origin + len(run["decisions"]), observation={}, receipt={}))
                ep.ego.get_location.side_effect = lambda: SimpleNamespace(
                    x=len(run["decisions"]), y=0., z=0.)
                return ep

            with patch.object(evaluator, "Episode", side_effect=make_episode):
                results = evaluator.f02(h)
            self.assertEqual([c.args for c in h.client.reload_world.call_args_list], [(True,)] * 4)
            self.assertEqual([r["seed"] for r in h.runs], [419, 419, 420, 420])
            self.assertEqual(len(results["trials"]), 2)

        replay(0)
        with self.assertRaisesRegex(AssertionError, "collision sequence"):
            replay(1)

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

    def test_f05_first_hit_requires_compatible_semantics_and_preserves_raw_none(self):
        evaluator = load_evaluator()

        class Point(SimpleNamespace):
            def distance(self, other):
                return math.dist(evaluator.xyz(self), evaluator.xyz(other))

        def point(x=0., y=0., z=0.):
            return Point(x=x, y=y, z=z)

        def actor(number, model, x):
            def translate(p):
                p.x += x
            tf = SimpleNamespace(location=point(x), rotation=SimpleNamespace(yaw=0.), transform=translate)
            box = SimpleNamespace(location=point(), extent=point(.3, .3, 1.))
            return SimpleNamespace(id=number, type_id=model, bounding_box=box, get_transform=lambda: tf)

        e = evaluator.Episode.__new__(evaluator.Episode)
        e.api, e.world, e.run, e.frame = SimpleNamespace(Location=Point), Mock(), dict(rays=[]), 12
        e.ego, walker, van = actor(1, evaluator.SEDAN, 0.), actor(2, evaluator.PERSON, 10.), actor(3, evaluator.VAN, 5.)
        e.actors = dict(ego=e.ego, pedestrian=walker, van=van)

        def ray(*points):
            e.world.cast_ray.return_value = [SimpleNamespace(label=s, location=point(x)) for s, x in points]
            visible = e.sight(walker, True)
            rays = e.run["rays"][-1]["hits"]
            self.assertEqual(len(rays), 7)
            self.assertAlmostEqual(rays[2]["target"][0], 10. + .35 * .3)
            self.assertEqual(visible, rays[0]["visible"])
            return rays[0]

        # Geometry alone used to accept a building 20 cm behind the walker.
        self.assertFalse(ray(("Buildings", 10.2))["visible"])
        self.assertFalse(ray(("Car", 10.))["visible"])
        self.assertFalse(ray(("Buildings", 5.))["van_hit"])
        self.assertFalse(ray()["visible"])
        for label in ("Car", "Truck", "Bus", "Vehicles"):
            self.assertTrue(ray((label, 5.))["van_hit"])
        self.assertFalse(evaluator.inside(walker, point(10., .5)))
        self.assertTrue(evaluator.inside(van, point(5., .5)))
        self.assertFalse(evaluator.inside(walker, point(10.46)))
        self.assertFalse(evaluator.inside(walker, point(10., 0., 1.21)))
        # Unattributed intermediate NONE (x=2.0, outside ego, walker shell, and van)
        # must remain an opaque blocker rather than silently passing as visible.
        hit = ray(("Pedestrians", 10.), ("NONE", 2.))
        self.assertFalse(hit["visible"] or hit["van_hit"])
        self.assertEqual(hit["label"], "NONE")
        self.assertEqual([p["label"] for p in hit["raw_hits"]], ["Pedestrians", "NONE"])
        self.assertEqual(hit["skipped_none_hits"], [])
        # A NONE hit inside a third-party blocker (van at x=5) must still block visibility.
        hit = ray(("Pedestrians", 10.), ("NONE", 5.))
        self.assertFalse(hit["visible"] or hit["van_hit"])
        self.assertEqual(hit["label"], "NONE")
        self.assertEqual(hit["skipped_none_hits"], [])
        # Positively attributed self-colliders: ego (x=0.4), target walker box (x=9.9),
        # and target walker UE4 walking/AI shell (x=9.2, 0.8 m from walker center).
        for x, expected_attr in ((.4, "ego_self_collider"),
                                 (9.9, "target_self_collider"),
                                 (9.2, "target_walker_self_shell")):
            hit = ray(("Pedestrians", 10.), ("NONE", x))
            self.assertTrue(hit["visible"])
            self.assertEqual(len(hit["skipped_none_hits"]), 1)
            self.assertEqual(hit["skipped_none_hits"][0]["attribution"], expected_attr)
        # Unattributed NONE just outside walker shell (x=9.05, dist 0.95 m > 0.90 m) blocks.
        hit = ray(("Pedestrians", 10.), ("NONE", 9.05))
        self.assertFalse(hit["visible"])
        self.assertEqual(hit["label"], "NONE")
        # Optically depth-verified transparent map trigger at x=2.0 is positively attributed and skipped.
        e.transparent_triggers = [dict(point=[2., 0., 0.], camera_dist_m=4., rendered_depth_m=40.)]
        hit = ray(("Pedestrians", 10.), ("NONE", 2.))
        self.assertTrue(hit["visible"])
        self.assertEqual(hit["skipped_none_hits"][0]["attribution"], "verified_transparent_map_trigger")
        e.transparent_triggers = ()
        hit = ray(("Truck", 5.), ("NONE", 5.))
        self.assertTrue(hit["ambiguous"])
        self.assertFalse(hit["visible"] or hit["van_hit"])

    def test_f05_missing_silhouette_after_tick_ten_or_false_reveal_fails(self):
        evaluator = load_evaluator()

        @contextmanager
        def episode(name):
            actors = {}
            run = dict(decisions=[], rays=[])
            h.runs.append(run)
            e = Mock(run=run, actors=actors, sign=-1, frame=0)

            def spawn(role, model, x, y):
                if role == "pedestrian":
                    self.assertEqual(y, -3.8)
                actors[role] = SimpleNamespace(id=len(actors) + 1)
                return actors[role]

            def observe():
                revealed = name == "present" and e.frame == reveal
                hits = [dict(visible=False, van_hit=True, label="Truck") for _ in range(7)]
                if e.frame == 11 and missing:
                    hits[-1].update(van_hit=False, label=None)
                if revealed:
                    hits[-1].update(visible=True, van_hit=False, label=label)
                run["rays"].append(dict(frame=e.frame, actor_id=2, hits=hits))
                return dict(visible_front_tracks=["walker"] if revealed else []), ({1, 2} if revealed else {1})

            def drive(msg):
                run["decisions"].append(dict(observation=msg, receipt={}))
                e.frame += 1

            e.spawn.side_effect, e.observe.side_effect, e.drive.side_effect = spawn, observe, drive
            yield e

        for reveal, missing, label, error in ((10, False, "Pedestrians", "before walking"),
                                             (12, True, "Pedestrians", "tick 11"),
                                             (12, False, "Buildings", "reveal"),
                                             (12, False, "Pedestrians", None)):
            h = SimpleNamespace(episode=episode, runs=[])
            if error:
                with self.assertRaisesRegex(AssertionError, error):
                    evaluator.f05(h)
            else:
                self.assertEqual(evaluator.f05(h)["identical_prefix_ticks"], 12)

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

    def test_f07_unbraked_coast_is_not_a_brake_response(self):
        measure = load_evaluator().measure_pulse
        history = [dict(tick=i, speed_mps=7., ego_brake=.65 if i >= 0 else 0.,
                        brake=.4 if i == 5 else 0., decel_mps2=5. if i == 0 else 0.)
                   for i in range(-40, 30)]
        # Neither a coasting response nor a brake two frames before decel suffices.
        history[47]["decel_mps2"] = 3.
        with self.assertRaisesRegex(AssertionError, "measured follower braking"):
            measure(history)
        for t in (5, 6):
            rows = [dict(r) for r in history]
            rows[40 + t]["decel_mps2"] = 2.
            result = measure(rows)
            self.assertEqual(result["decel_onset_tick"], 0)
            self.assertEqual(result["brake_onset_tick"], 5)
            self.assertAlmostEqual(result["rho_f_decel_est"], .05)
            self.assertAlmostEqual(result["rho_f_brake_est"], .30)
            self.assertAlmostEqual(result["rho_f_est"], .30)
            self.assertEqual(result["b_f_est"], 2.)
        # Earliest positive brake tick (tick 2) must be reported even if decel > 0.5 starts at tick 4.
        gradual = [dict(tick=i, speed_mps=7., ego_brake=.65 if i >= 0 else 0.,
                        brake=.09 if i in (2, 3) else (.7 if i >= 4 else 0.),
                        decel_mps2=2.5 if i >= 4 else 0.) for i in range(-40, 30)]
        res = measure(gradual)
        self.assertEqual(res["brake_onset_tick"], 2)
        self.assertEqual(res["decel_onset_tick"], 4)
        self.assertAlmostEqual(res["rho_f_brake_est"], .15)
        self.assertAlmostEqual(res["rho_f_decel_est"], .25)

    def test_f08_fixture_checks_live_config_stopping_tail_and_both_speed_traces(self):
        evaluator = load_evaluator()
        config = dict(ego_brake_mps2=6., ego_delay_s=.3, follower_brake_mps2=5., follower_delay_s=1.3)

        @contextmanager
        def episode(name):
            # Exercise the fixture and real policy using a deterministic velocity actuator.
            run = dict(decisions=[], collisions=[])
            h.runs.append(run)
            e = evaluator.Episode.__new__(evaluator.Episode)
            e.run, e.actors, e.sign, e.frame, e.worker_python = run, {}, 1, 0, sys.executable
            e.api = SimpleNamespace(VehicleControl=SimpleNamespace)
            e.ego = Mock()
            e.ego.bounding_box.extent.x = 2.
            follower = Mock()
            e.actors["rear"] = follower
            e.spawn, e.settle, e.gap = Mock(), Mock(), Mock(return_value=10.)
            gap = 18. if name == "tight" else 35.
            e.observe = lambda: (step(e.frame, speed_mps=13., cue=True,
                                      rear=[dict(gap_m=gap, speed_mps=14.)]), set())
            server = PolicyWorkerServer()

            def request(msg):
                reply = server.handle(msg)
                if truncate and msg["cmd"] == "feedback":
                    reply["rear_min_gap_m"] = 8.555
                return reply

            def tick(controls, target_velocities):
                i = e.frame
                e.frame += 1
                e.ego.get_control.return_value = controls[0][1]
                ((actor, target),) = target_velocities
                self.assertIs(actor, follower)
                self.assertAlmostEqual(target, max(0., 14. - .25 * max(0, i + 1 - 26)))
                error = 1. if name == drift_arm and i == 48 else 0.
                follower.get_velocity.return_value = SimpleNamespace(x=target + error, y=0., z=0.)

            e.tick = tick
            with patch.object(evaluator, "WorkerProcessClient", return_value=SimpleNamespace(request=request)):
                yield e
            self.assertEqual(run["config"], config)
            e.settle.assert_called_once_with(13., 14.)
            e.spawn.assert_any_call("rear", evaluator.SEDAN, -gap - .15 - 4.)

        for drift_arm, truncate in ((None, False), ("tight", False), ("loose", False), (None, True)):
            h = SimpleNamespace(runs=[], episode=episode)
            if drift_arm or truncate:
                with self.assertRaisesRegex(AssertionError, "stopping tail" if truncate else "tracking bound"):
                    evaluator.f08(h)
                continue
            result = evaluator.f08(h)
            for name, extra in (("tight", 0.), ("loose", 17.)):
                arm = result[name]
                self.assertAlmostEqual(arm["nominal"]["gap_at_2s_m"], 8.555 + extra)
                self.assertAlmostEqual(arm["nominal"]["min_time_s"], 4.1)
                self.assertAlmostEqual(arm["predicted_min_gap_m"], -1.816666666666667 + extra)
                self.assertEqual(arm["follower_brake_tick"], 26)
                self.assertAlmostEqual(arm["follower_mean_decel_mps2"], 5.)
                self.assertAlmostEqual(arm["max_speed_error_mps"], 0.)
                self.assertEqual(arm["rear_feasible"], name == "loose")

    def test_f08_checks_measured_delay_even_with_small_speed_errors(self):
        check = load_evaluator().check_follower
        for onset in (25, 27):
            # A one-tick skew stays inside the 0.5 m/s speed tolerance.
            speeds = [max(0., 14. - .25 * max(0, i + 1 - onset)) for i in range(90)]
            with self.assertRaisesRegex(AssertionError, "braking onset"):
                check(speeds)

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
