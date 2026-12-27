"""Offline Turn-8 CARLA regressions with isolated policy workers."""
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
import gzip
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from test_contingency_arms_and_firewall import logged_step, step

with patch.object(sys, "path", sys.path.copy()):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/hegel_contingency"))
    import evaluate_v4_engineering_screen as screen
    import run_carla_dev12_matrix as matrix
    import run_v4_online_hegel_loop as loop


VERSIONS = dict(client="0.9.15", server="0.9.15")
DRIFT_SPEED = 13.000000000000002  # Next representable float above 13 m/s.


def _args():
    return matrix._matrix_parser().parse_args(["--worker-python", sys.executable, "--library-version", "v2"])


def _plan(directory, action="PASS", *, probe=False):
    args = _args()
    tree = dict(schema="hegel-tree/1", library_version="v2",
                root=dict(leaf=matrix.bank.continuation_action(action, "v2")))
    args.tree_json = loop._write(directory / (action + ".json"), tree)
    args.discover_prior_probe = probe
    if not probe:
        support = loop._fit_support(tree, [], {}, "v2")
        args.leaf_support_json = loop._write(directory / (action + "-support.json"), support)
    config = matrix._policy_config(args, loop.ARM)
    return SimpleNamespace(args=args, arm=loop.ARM, tree=tree, config=config,
                           seal=matrix.policy_seal(loop.ARM, config, worker_python=args.worker_python))


def _reference(arm, root, source_manifest_digest, *, ticks=70 + 87):
    """A 3.5 s approach, one actionable occlusion, a visible emergency, then a clear road."""
    args = _args()
    config = matrix._policy_config(args, arm)
    seal = matrix.policy_seal(arm, config, worker_python=args.worker_python)
    name = "%02d/E/exogenous/%s" % (root["root_id"], arm)
    run = matrix._new_run(args, root, name, "E", config, VERSIONS, source_manifest_digest)
    run.update(mode="contingency", actors=dict(ego=1, van=2), models=dict(ego=matrix.fixtures.SEDAN),
               origin_frame=100, origin_m=4.5, start_m=4.5, reference_m=50., largemap_ray_origin=[-3000., 1000.],
               posted_speed_limit_mps=13., controller_speed_limit_mps=13., verified_transparent_triggers=[],
               timeline=dict(observation_start_frame=100, follower_cohort=args.follower_cohort),
               snapshots=[dict(frame=100)], rays=[dict(frame=100)], physx_t0_retries=1)
    with matrix.WorkerProcessClient(args.worker_python, matrix.WORKER_SCRIPT) as worker:
        ack = worker.request(dict(cmd="reset", mode="contingency", episode_id="episode", config=config))
        run.update(prior_sha256=ack["prior_sha256"], settings_digest=ack["settings_digest"],
                   native_backend=seal["native_backend"])
        for i in range(ticks):
            if i == 70:
                observation = step(i, gap=25.)
            elif i == 71:
                observation = step(i, gap=18.65, van_y=2.01)
            else:
                observation = step(i, gap=None)
            offer = worker.request(observation)
            # CARLA's automatic gear makes actual feedback distinct from the offer.
            applied = dict(offer["u_selected"], gear=2)
            receipt = worker.request(dict(cmd="feedback", applied=applied))
            run["snapshots"].append(dict(frame=101 + i))
            run["decisions"].append(dict(frame=100 + i, applied_frame=101 + i, observation=observation,
                                         policy_ns=0, offered_trace=offer["trace_digest"], receipt=receipt))
    count = len(run["decisions"])
    metrics = dict(script_executed=True, completed=True, legal=True, timeout=False, follower_tracking_ok=True,
                   ticks=count, horizon_seconds=count * matrix.fixtures.DT)
    return dict(root_id=root["root_id"], root=root, mechanism=root["mechanism"], arm=arm, regime="E",
                timing="exogenous", status="PASS", safe=True, metrics=metrics, run=run, seal=seal)


class SharedPrefixWorkerTests(unittest.TestCase):
    root = dict(root_id=17, town="Town13", mechanism="occ_ped_dart", partition="discover",
                family_uid="synthetic", prehistory_s=3.5)
    digest = "d" * 64
    name = "17/E/exogenous/HEGEL_TREE"

    @classmethod
    def setUpClass(cls):
        cls.emg = _reference("B0_emg", cls.root, cls.digest)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.pool = matrix._WorkerPool()
        self.addCleanup(self.pool.close_all)

    def _reuse(self, plan, reference):
        return matrix._try_shared_prefix_emg_reuse(
            plan.args, self.root, self.name, "E", "exogenous", plan, reference,
            VERSIONS, self.digest, self.pool)

    def _check_shards(self, base, emg, row, plan):
        key = "17", "E", "exogenous"
        refs, candidate = self.folder / "refs.jsonl", self.folder / "candidate.jsonl"
        refs.write_text(matrix.encode_msg(base) + matrix.encode_msg(emg))
        candidate.write_text(matrix.encode_msg(row))
        done, roots = matrix._completed(candidate, resume=True, seals={loop.ARM: plan.seal})
        self.assertEqual((done, roots), ({(17, "E", "exogenous", loop.ARM)}, {17: self.root}))
        panels, seals, _, failures = matrix._load_panels([refs, candidate], retain_traces=True)
        self.assertFalse(failures)
        cell = panels[key]
        self.assertEqual(cell[loop.ARM]["coupling"].first_divergence_tick, 71)
        direct = matrix._couple(cell["B0_emg"], cell[loop.ARM].copy())
        self.assertTrue(direct.coupled_through_divergence)
        self.assertIsNone(direct.first_divergence_tick)
        self.assertFalse(screen._vs_emergency(panels, staged=True)["protected_harms"])

        panel = object.__new__(loop.DiscoverPanel)
        panel.args = SimpleNamespace(dry_run_replay=False, wait_mode="full_wait",
                                     monitor_version="predictive_v1", conditional_recovery=True)
        panel.roots, panel.keys, panel.version = {"17": self.root}, {key}, "v2"
        panel.manifest_digest, panel.stack, panel.execution_options = self.digest, None, None
        panel.reference = panel.emergency_reference = panels
        trials = panel._load(candidate, {loop.ARM}, tree=plan.tree, support=plan.args.leaf_support_json)
        panel._verify_probe(trials)
        self.assertEqual(panel.policy_digest, seals[loop.ARM].digest())
        matrix._verify_worker_trace(row["run"]["decisions"], plan.seal["settings"], sys.executable,
                                    causal_config=plan.config)

    def test_pass_and_guarded_v4_preserve_only_world_evidence(self):
        base = _reference("B0", self.root, self.digest)
        for action, route in (("PASS", "PASS"), ("FULL_ADMISSIBLE", "UNSUPPORTED_LEAF_PASS")):
            with self.subTest(action=action):
                plan = _plan(self.folder, action)
                emg = deepcopy(self.emg)
                ref = emg["run"]
                if action == "FULL_ADMISSIBLE":
                    emg["safe"] = emg["metrics"]["completed"] = False
                    ref["collisions"].append(dict(frame=202, actor_id=1, other_actor_id=2))
                    ref.update(missing_actor_ids=[2], post_collision_route_exit=True,
                               post_collision_route_exit_frame=257)
                original = matrix.encode_msg(emg)
                # Exercise CARLA's isolated verification path on the collision case.
                runtime = sys if action == "PASS" else SimpleNamespace(version_info=(3, 8))
                with patch.object(matrix, "sys", runtime):
                    row = self._reuse(plan, emg)
                self.assertEqual(matrix.encode_msg(emg), original)
                self.assertEqual((row["status"], row["safe"], row["seal"]), ("PASS", emg["safe"], plan.seal))
                run = row["run"]
                self.assertEqual(run["shared_prefix_execution"], dict(
                    schema="shared-prefix-reuse/1", reference_arm="B0_emg",
                    reference_seal_digest=matrix.make_packet_digest(emg["seal"]),
                    verified_ticks=len(ref["decisions"]), first_divergence_tick=None, carla_rollout_reused=True))
                self.assertEqual((run["name"], run["mode"], run["physx_t0_retries"]), (self.name, "contingency", 0))
                self.assertEqual(row["metrics"], emg["metrics"])
                self.assertIsNot(row["metrics"], emg["metrics"])
                self.assertEqual(run["config"], plan.config)
                self.assertIsNot(run["config"], plan.config)
                for key in ("actors", "models", "snapshots", "rays", "timeline", "largemap_ray_origin",
                            "collisions", "scene_contacts", "verified_transparent_triggers"):
                    self.assertEqual(run[key], ref[key])
                    self.assertIsNot(run[key], ref[key])
                if not row["safe"]:
                    self.assertEqual(run["missing_actor_ids"], [2])
                    self.assertTrue(run["post_collision_route_exit"])
                    self.assertEqual(run["post_collision_route_exit_frame"], 257)
                self.assertEqual(run["tree_sha256"], loop.tree_digest(plan.tree))
                self.assertEqual(run["leaf_support_digest"],
                                 loop.canonical_digest(matrix.decode_msg(plan.args.leaf_support_json.read_bytes())))
                decisions = run["decisions"]
                self.assertEqual(decisions[70]["receipt"]["route_status"], route)
                self.assertEqual(decisions[71]["receipt"]["arbitration_reason"], "visible_emergency")
                self.assertEqual(len(ref["decisions"]), len(decisions))
                for old, new in zip(ref["decisions"], decisions):
                    self.assertEqual((old["frame"], old["applied_frame"]), (new["frame"], new["applied_frame"]))
                    self.assertEqual(matrix.encode_msg(new["observation"]), matrix.encode_msg(old["observation"]))
                    self.assertIsNot(new["observation"]["ego"], old["observation"]["ego"])
                    self.assertGreater(new["policy_ns"], 0)
                    self.assertNotEqual(old["offered_trace"], new["offered_trace"])
                    a, b = old["receipt"], new["receipt"]
                    for command in ("u_selected", "u_applied"):
                        self.assertEqual(matrix.encode_msg(a[command]), matrix.encode_msg(b[command]))
                    for field in ("tree_sha256", "leaf_support_digest", "settings_digest"):
                        self.assertEqual(b[field], run[field])
                        self.assertNotEqual(b[field], a.get(field))
                    self.assertNotEqual(a["trace_digest"], b["trace_digest"])
                self._check_shards(base, emg, row, plan)

    def test_first_different_offer_stops_before_feedback(self):
        # A live unguarded Discover request fires at tick 70. A separate PASS
        # case checks that even a signed-zero difference defeats exact reuse.
        request = matrix.WorkerProcessClient.request
        for action, tick in (("FULL_ADMISSIBLE", 70), ("PASS", 102)):
            with self.subTest(action=action):
                plan = _plan(self.folder, action, probe=action != "PASS")
                commands = []

                def record(worker, message):
                    reply = request(worker, message)
                    if message["cmd"] in ("step", "feedback"):
                        commands.append(message["cmd"])
                    if message.get("decision_ns") == tick * 50_000_000:
                        if action == "PASS":
                            reply["u_selected"]["steer"] = -0.
                        else:
                            self.assertGreater(reply["u_selected"]["brake"], 0.)
                    return reply

                with patch.object(matrix.WorkerProcessClient, "request", record):
                    self.assertIsNone(self._reuse(plan, self.emg))
                self.assertEqual(commands, ["step", "feedback"] * tick + ["step"])

    def test_invalid_reference_cannot_authorize_an_identical_policy(self):
        plan = _plan(self.folder)
        forged = deepcopy(self.emg)
        forged["run"]["decisions"][102]["receipt"]["trace_digest"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "worker trace"):
            self._reuse(plan, forged)
        with self.assertRaisesRegex(ValueError, "safety"):
            self._reuse(plan, dict(self.emg, safe=False))

    def test_truncated_comparator_cannot_authorize_reuse(self):
        plan = _plan(self.folder)
        candidate = self._reuse(plan, self.emg)
        emg = _reference("B0_emg", self.root, self.digest, ticks=158)
        emg["run"]["decisions"].pop()
        # Even rewriting both metrics to match the 157 remaining ticks leaves a physical tail.
        for ticks, horizon, reason in ((158, 158, "ticks"), (158, 157, "ticks"),
                                       (157, 158, "horizon"), (157, 157, "snapshot")):
            with self.subTest(ticks=ticks, horizon=horizon):
                emg["metrics"].update(ticks=ticks, horizon_seconds=horizon * matrix.fixtures.DT)
                with self.assertRaisesRegex(ValueError, reason):
                    self._reuse(plan, emg)
                with self.assertRaisesRegex(ValueError, reason):
                    matrix._verify_shared_prefix([emg, candidate], False, False)

    def test_reuse_requires_snapshots_and_a_real_collision_for_route_exit(self):
        plan = _plan(self.folder)
        emg = deepcopy(self.emg)
        run = emg["run"]
        for snapshots in ([], None, (run["snapshots"][-1],)):
            with self.subTest(snapshots=snapshots), patch.dict(run, snapshots=snapshots):
                with self.assertRaisesRegex(ValueError, "snapshot"):
                    self._reuse(plan, emg)
        run.update(post_collision_route_exit=True, post_collision_route_exit_frame=run["snapshots"][-1]["frame"])
        with self.assertRaisesRegex(ValueError, "post_collision_route_exit requires recorded collisions"):
            self._reuse(plan, emg)

    def test_completed_trajectory_requires_full_horizon_even_when_all_clocks_agree(self):
        plan = _plan(self.folder)
        emg = deepcopy(self.emg)
        run = emg["run"]
        run["decisions"].pop()
        run["snapshots"].pop()
        count = len(run["decisions"])
        emg["metrics"].update(ticks=count, horizon_seconds=count * matrix.fixtures.DT)
        for completed in (True, False):
            emg["metrics"].update(completed=completed, geometric_completed=not completed)
            with self.subTest(completed=completed), self.assertRaisesRegex(ValueError, "minimum completion horizon"):
                self._reuse(plan, emg)

    def test_comparator_requires_complete_contiguous_decision_clock(self):
        plan = _plan(self.folder)
        for field in ("ticks", "horizon_seconds", "start", "frame", "applied_frame", "decision_ns", "exit"):
            with self.subTest(field=field):
                emg = deepcopy(self.emg)
                run = emg["run"]
                tick = run["decisions"][86]
                if field in ("ticks", "horizon_seconds"):
                    del emg["metrics"][field]
                elif field == "start":
                    run["timeline"]["observation_start_frame"] += 1
                elif field == "decision_ns":
                    tick["observation"][field] += 1
                elif field == "exit":
                    run["collisions"].append(dict(frame=202, actor_id=1, other_actor_id=2))
                    run.update(post_collision_route_exit=True, post_collision_route_exit_frame=258)
                else:
                    tick[field] += 1
                with self.assertRaisesRegex(ValueError, "B0_emg trajectory"):
                    self._reuse(plan, emg)

    def test_direct_coupling_failure_or_divergence_blocks_publication(self):
        plan = _plan(self.folder)
        for coupled, tick in ((False, None), (True, 102)):
            outcome = SimpleNamespace(coupled_through_divergence=coupled, first_divergence_tick=tick)
            with self.subTest(outcome=outcome), patch.object(matrix, "_couple", return_value=outcome):
                with self.assertRaisesRegex(ValueError, "direct B0_emg coupling"):
                    self._reuse(plan, self.emg)

    def test_feedback_mismatch_discards_worker(self):
        plan = _plan(self.folder)
        request = matrix.WorkerProcessClient.request
        clients = []

        def change_feedback(worker, message):
            reply = request(worker, message)
            if message["cmd"] == "feedback":
                clients.append(worker)
                reply["u_applied"]["gear"] += 1
            return reply

        with patch.object(matrix.WorkerProcessClient, "request", change_feedback):
            with self.assertRaisesRegex(ValueError, "feedback"):
                self._reuse(plan, self.emg)
        discarded, = clients
        self.assertIsNotNone(discarded.process.poll())


class LargeMapWarmupTests(unittest.TestCase):
    api = SimpleNamespace(Location=SimpleNamespace, Rotation=SimpleNamespace,
                          Transform=lambda loc, rot: (vars(loc), vars(rot)))
    root = dict(town="Town13", route=[[-1910, 204, 3], [-2015, 136, 4]],
                rotations=[[1, 2, 3], [4, 5, 6]],
                upstream_extension=dict(route=[[-1900, 210, 2]], rotations=[[7, 8, 9]]))

    def setUp(self):
        self.prev = SimpleNamespace(synchronous_mode=False, fixed_delta_seconds=None,
                                    spectator_as_ego=True, no_rendering_mode=False)
        self.args = SimpleNamespace(no_rendering_rollout=True)
        self.world = Mock()
        self.world.get_settings.return_value = self.prev
        self.library = self.world.get_blueprint_library.return_value

    def test_both_endpoints_hero_ticks_and_restore(self):
        bp = self.library.find.return_value
        start, end = self.world.start, self.world.end
        self.world.try_spawn_actor.side_effect = [start, end]
        matrix._stabilize_largemap_origin(self.api, self.world, self.root, self.args)
        self.library.find.assert_called_once_with(matrix.fixtures.SEDAN)
        bp.set_attribute.assert_called_once_with("role_name", "hero")
        sync = SimpleNamespace(synchronous_mode=True, fixed_delta_seconds=matrix.fixtures.DT,
                               spectator_as_ego=False, no_rendering_mode=True)
        self.assertEqual(self.world.apply_settings.call_args_list, [call(sync), call(self.prev)])
        self.assertFalse(self.prev.synchronous_mode)
        self.assertTrue(self.prev.spectator_as_ego)
        self.assertEqual(self.world.mock_calls[-13:], [
            call.try_spawn_actor(bp, (dict(x=-1900., y=210., z=2.5), dict(pitch=7., yaw=8., roll=9.))),
            call.tick(), call.tick(), call.tick(), call.start.destroy(), call.tick(),
            call.try_spawn_actor(bp, (dict(x=-2015., y=136., z=4.5), dict(pitch=4., yaw=5., roll=6.))),
            call.tick(), call.tick(), call.tick(), call.end.destroy(), call.tick(),
            call.apply_settings(self.prev)])

    def test_fallback_blocked_spawn_and_cleanup_on_tick_error(self):
        self.library.find.side_effect = RuntimeError("missing sedan")
        bp = Mock()
        bp.has_attribute.return_value = False
        self.library.filter.return_value = [bp]
        self.world.try_spawn_actor.side_effect = [None, self.world.end]
        self.world.tick.side_effect = [RuntimeError("lost tick"), None]
        with self.assertRaisesRegex(RuntimeError, "lost tick"):
            matrix._stabilize_largemap_origin(self.api, self.world, dict(self.root, town="Town12"), self.args)
        self.library.filter.assert_called_once_with("vehicle.*")
        bp.set_attribute.assert_not_called()
        self.assertEqual(self.world.try_spawn_actor.call_count, 2)
        self.assertEqual(self.world.mock_calls[-4:],
                         [call.tick(), call.end.destroy(), call.tick(), call.apply_settings(self.prev)])

    def test_noop_on_small_towns_missing_capabilities_or_empty_geometry(self):
        for town in ("Town06", "Town15"):
            matrix._stabilize_largemap_origin(self.api, self.world, dict(self.root, town=town), self.args)
        for root in (dict(town="Town11", rotations=[[0, 0, 0]]), dict(town="Town13", route=[[1, 2, 3]])):
            matrix._stabilize_largemap_origin(self.api, self.world, root, self.args)
        matrix._stabilize_largemap_origin(None, SimpleNamespace(), self.root, self.args)
        self.assertFalse(self.world.mock_calls)


LANE = dict(lane_width_m=3.5, left_boundary_m=-1.75, right_boundary_m=1.75, relative_heading_rad=0.,
            ego_half_length_m=2., ego_half_width_m=1., ego_box_offset_x_m=0., ego_box_offset_y_m=0.,
            ego_box_yaw_rad=0., geometry_source="map", geometry_valid=True)


def _observation(geometry=False, i=0):
    obs = step(i, gap=None)
    if geometry:
        obs["ego"].update(LANE)
        speed = next(packet for packet in obs["packets"] if packet["sensor"] == "speed")
        speed["digest"] = matrix.make_packet_digest(obs["ego"])
    return obs


class ContinuationRetryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        plan = _plan(self.folder)
        self.args = plan.args
        self.args.regimes = "N"
        self.manifest = dict(
            sha256="d" * 64, corridors=[dict(corridor_uid="c", town="Town12", family_uid="f")],
            scenarios=[dict(root_id=0, partition="discover", corridor_uid="c", mechanism="adj_cut_in")])
        self.args.manifest_v2 = loop._write(self.folder / "manifest.json", self.manifest)
        incumbent = matrix._tree_worker()
        incumbent.handle(dict(cmd="reset", mode="contingency", episode_id="episode", config=plan.config))
        self.trace = [logged_step(incumbent, step(i)) for i in range(3)]
        self.args.continuation_request_json = loop._write(self.folder / "request.json", dict(
            root_id=0, regime="N", timing="exogenous", anchor_tick=2, policies=["PASS"],
            anchor_trace_decisions=self.trace))

    def _run(self, name, drift_ticks=(), on_setup=None):
        """Use real branch replay, worker feedback, sensor cleanup and trace verification."""
        self.args.continuation_out_jsonl = self.folder / (name + ".jsonl")
        self.runs = []

        @contextmanager
        def episode(api, client, world, args, root, run):
            self.runs.append(run)
            attempt = run["physx_t0_retries"]
            drift = drift_ticks[attempt] if attempt < len(drift_ticks) else None
            e = matrix._BranchEpisode(SimpleNamespace(api=api, world=world, args=args, path=[], sign=1), run)
            e.frame = e.origin_frame = 100
            e.ego = SimpleNamespace(get_control=lambda: e.actual)
            e.position = lambda actor: (56., 0.)
            e.log.drain = Mock()
            e.worker = SimpleNamespace(request=matrix._tree_worker().handle, close=Mock())
            matrix._reset_policy(e.worker, run, "contingency", run["config"])
            run.update(origin_m=0., actors=dict(ego=1, van=2, rear=4))

            def advance(controls, targets):
                e.actual = controls[0][1]
                e.frame += 1

            def observe():
                i = e.frame - e.origin_frame
                return (step(i, v=DRIFT_SPEED) if i == drift else step(i)), {2}

            e.tick, e.observe = advance, observe
            if on_setup:
                on_setup(e)
            try:
                yield e
            finally:
                e.close()

        api = SimpleNamespace(VehicleControl=SimpleNamespace)
        with patch.multiple(matrix, _v2_manifest=Mock(return_value=self.manifest),
                            _connect=Mock(return_value=(api, None, VERSIONS)), _load_rollout_town=Mock(),
                            _stabilize_largemap_origin=Mock(), _episode=episode,
                            _setup=Mock(return_value=(SimpleNamespace(id=2), SimpleNamespace(id=3))),
                            _lane_footprint=Mock(return_value=(0., True))):
            matrix._run_continuations(self.args)

    def test_retries_prefix_and_anchor_before_dispatch_and_records_both_diffs(self):
        self._run("retry", drift_ticks=(1, 2))
        row, = matrix.iter_jsonl(self.args.continuation_out_jsonl)
        self.assertEqual([len(run["decisions"]) for run in self.runs], [1, 2, 87])
        self.assertTrue(all(run["largemap_origin_stabilized"] for run in self.runs))
        self.assertEqual((row["safe"], row["physx_t0_retries"]), (True, 2))
        self.assertEqual(row["discarded_retry_attempts"], [
            dict(attempt=n, reason="common prefix observation mismatch at tick %d" % i, ticks=i, collisions=0)
            for n, i in enumerate((1, 2))])
        self.assertEqual(row["discarded_t0_observation_diffs"], [
            dict(attempt=n, differences=matrix._t0_observation_diff(step(i), step(i, v=DRIFT_SPEED)))
            for n, i in enumerate((1, 2))])
        self.assertNotIn("t0_observation_diff", self.runs[-1])
        self.assertEqual(row["prefix_digest"], matrix.bank.verify_common_prefix(self.trace, row["branch_trace"], 2))
        self.assertEqual(row["branch_trace"][2]["observation"], self.trace[2]["observation"])

    def test_ego_and_scene_contacts_block_retry_even_on_drain_or_close(self):
        for role, tick in (("ego", 1), ("rear", 2)):
            for arrival in ("recorded", "pending", "close"):
                with self.subTest(role=role, arrival=arrival):
                    def contact(e):
                        if role == "ego":
                            log = e.log
                            sensor = e.sensor = Mock()
                        else:
                            log = e.scene_logs[role] = matrix.fixtures.CollisionLog(role)
                            sensor = e.scene_sensors[role] = Mock()
                        log.drain = Mock()
                        hit = dict(frame=100 + tick, actor_id=e.run["actors"][role], other_actor_id=2)
                        if arrival == "recorded":
                            log.events.append(hit)
                        elif arrival == "pending":
                            log.drain.side_effect = lambda: log.events.append(hit) if not log.events else None
                        else:
                            sensor.stop.side_effect = lambda: log.events.append(hit)

                    reason = "common prefix observation mismatch at tick %d with recorded contact" % tick
                    with self.assertRaisesRegex(ValueError, reason) as failure:
                        self._run(role + arrival, drift_ticks=(tick,), on_setup=contact)
                    # Only a late callback should reach the retry handler after cleanup.
                    if arrival == "close":
                        self.assertIsInstance(failure.exception.__cause__, matrix._PhysXT0Mismatch)
                    else:
                        self.assertIsNone(failure.exception.__cause__)
                    run, = self.runs
                    self.assertEqual(run["physx_t0_retries"], 0)
                    self.assertTrue(run["t0_observation_diff"])
                    self.assertTrue(run["collisions" if role == "ego" else "scene_contacts"])
                    self.assertEqual(self.args.continuation_out_jsonl.read_bytes(), b"")

    def test_offer_and_feedback_mismatches_never_retry(self):
        for cmd, reason in (("step", "incumbent offer"), ("feedback", "common prefix feedback")):
            with self.subTest(cmd=cmd):
                def corrupt(e):
                    request = e.worker.request

                    def reply(message):
                        result = request(message)
                        if message["cmd"] == cmd and len(e.run["decisions"]) == 1:
                            result["trace_digest"] = "0" * 64
                        return result

                    e.worker.request = reply

                with self.assertRaisesRegex(ValueError, reason + " mismatch at tick 1"):
                    self._run(cmd, on_setup=corrupt)
                run, = self.runs
                self.assertEqual(run["physx_t0_retries"], 0)
                self.assertNotIn("t0_observation_diff", run)
                self.assertEqual(self.args.continuation_out_jsonl.read_bytes(), b"")


class MatrixCollectionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.events = []
        self.prefixes = []
        self.roots = [dict(root_id=i, town="Town06", mechanism="occ_ped_dart") for i in range(2)]

    @contextmanager
    def _episode(self, api, client, world, entry, root, run, **kwargs):
        # Keep the real policy, IPC, drive and feedback paths. Replace only the world tick.
        self.events.append(("episode", root["root_id"], run["config"]["arm"]))
        ego = SimpleNamespace(get_control=lambda: ego.control)
        e = SimpleNamespace(run=run, ego=ego, position=lambda _: (0., 0.), frame=100,
                            worker_pool=entry.worker_pool, worker_python=entry.worker_python,
                            api=SimpleNamespace(VehicleControl=SimpleNamespace),
                            geometry=matrix._include_lane_geometry(entry, run["config"]))

        def tick(controls, targets):
            ego.control = controls[0][1]
            e.frame += 1
            run["snapshots"].append(dict(frame=e.frame))

        e.tick = tick
        triggers = kwargs["transparent_cache"].setdefault(matrix._corridor_cache_key(root), "[]")
        run.update(actors=dict(ego=1), timeline=dict(observation_start_frame=e.frame),
                   verified_transparent_triggers=json.loads(triggers))
        matrix._Episode.policy(e, "contingency", run["config"])
        try:
            yield e
        finally:
            e.worker_pool.release(e.worker_python, e.worker_script, e.worker)

    def _rollout(self, e, root, regime, timing, *, expected_t0_obs, prefix_refs=None):
        self.prefixes.append((e.run["config"]["arm"], [name for name, _, _ in prefix_refs or ()]))
        for i in range(87):
            obs = _observation(e.geometry, i)
            if i == 0 and expected_t0_obs is not None:
                self.assertEqual(matrix.encode_msg(obs), expected_t0_obs)
            matrix.fixtures.Episode.drive(e, obs)
        return dict(legal=True, script_executed=True, completed=True, follower_tracking_ok=True,
                    ticks=87, horizon_seconds=87 * matrix.fixtures.DT, timeout=False)

    def _collect(self, *args, rollout=None):
        def warm(api, world, root, entry):
            self.events.append(("warm", root["root_id"]))

        def canonical(api, client, world, entry, root, *rest):
            self.events.append(("canonical", root["root_id"]))
            return matrix.encode_msg(_observation())

        self.events.clear()
        self.prefixes.clear()
        output = StringIO()
        with patch.multiple(matrix, _connect=Mock(return_value=(None, None, VERSIONS)),
                            discover_firewalled_dev12_roots=Mock(return_value=self.roots),
                            _load_rollout_town=Mock(return_value=SimpleNamespace(get_spectator=Mock())),
                            _stabilize_largemap_origin=warm, _canonical_largemap_t0=canonical,
                            _episode=self._episode, _rollout=rollout or self._rollout), redirect_stdout(output):
            cli = ["--worker-python", sys.executable, "--library-version", "v2", "--regimes", "E",
                   "--roots", "0-%d" % (len(self.roots) - 1), *args]
            self.assertEqual(matrix.main(cli), 0)
        return output.getvalue()

    def _batch(self, arms, *, telemetry=False):
        entries = []
        for arm in arms:
            entry = dict(label=arm, arm=arm, out_jsonl=str(self.folder / (arm + ".jsonl.gz")))
            if arm == loop.ARM:
                tree = _plan(self.folder).args
                entry.update(tree_json=str(tree.tree_json), leaf_support_json=str(tree.leaf_support_json))
                if telemetry:
                    entry["telemetry_dir"] = str(self.folder / "sidecars")
            entries.append(entry)
        path = loop._write(self.folder / ("-".join(arms) + ".json"), dict(schema="arm-batch/1", entries=entries))
        return ["--arm-batch-json", str(path)]

    @contextmanager
    def _scripted_world(self, regimes, drift=None, on_setup=None):
        self.roots = [dict(self.roots[0], mechanism="adj_cut_in")]

        def setup(e, root, tight):
            e.path, e.sign = [], 1
            e.position = lambda actor: (56., 0.)
            e.drive = matrix.fixtures.Episode.drive.__get__(e)
            e.run["actors"]["van"] = 2
            if tight:
                e.run["actors"]["rear"] = 4
                e.actors = dict(rear=SimpleNamespace(id=4, get_velocity=lambda: SimpleNamespace(x=14., y=0., z=0.)))
                e.gap = lambda actor: 18.
            if on_setup:
                on_setup(e)

            def observe():
                i = len(e.run["decisions"])
                if regimes == "E" and i in (70, 71):
                    obs = step(i) if i == 70 else step(i, gap=18.65, van_y=2.01)
                else:
                    obs = step(i, gap=None, rear=18. if tight else None)
                if drift and drift(e, i):
                    obs = step(i, gap=None, v=DRIFT_SPEED)
                return obs, {2, 4}

            e.observe = observe
            return SimpleNamespace(id=2), SimpleNamespace(id=3)

        with patch.multiple(matrix, _setup=setup, _hazard=Mock(return_value=[]),
                            _lane_footprint=Mock(return_value=(0., True))):
            yield

    def _drive_batch(self, arms, *, regimes="E", drift=None, on_setup=None):
        """Run the real rollout loop and both worker types against a scripted world."""
        with self._scripted_world(regimes, drift, on_setup):
            self._collect(*self._batch(arms), "--regimes", regimes, rollout=matrix._rollout)
        return {arm: list(matrix.iter_jsonl(self.folder / (arm + ".jsonl.gz"))) for arm in arms}

    def test_chained_reuse_has_own_worker_receipts_seals_and_direct_coupling(self):
        arms = ["B0", "B0_emg", loop.ARM]
        # The Python 3.8 collector must launch the matrix verifier for both pairs.
        with patch.object(matrix, "sys", SimpleNamespace(version_info=(3, 8))):
            rows = self._drive_batch(arms, regimes="N,R")
        self.assertEqual(self.events, [("episode", 0, "B0")] * 2)
        paths = [self.folder / (arm + ".jsonl.gz") for arm in arms]
        panels, _, _, failures = matrix._load_panels(paths, retain_traces=True)
        self.assertFalse(failures)
        for index, regime in enumerate(("N", "R")):
            panel = panels["0", regime, "exogenous"]
            for ref, cand in zip(arms, arms[1:]):
                source, row = rows[ref][index], rows[cand][index]
                run = row["run"]
                shared = run["shared_prefix_execution"]
                self.assertEqual((shared["reference_arm"], shared["verified_ticks"]), (ref, 87))
                self.assertEqual(shared["reference_seal_digest"], matrix.make_packet_digest(source["seal"]))
                self.assertEqual(row["seal"], matrix.policy_seal(cand, run["config"], worker_python=sys.executable))
                self.assertNotEqual(run["settings_digest"], source["run"]["settings_digest"])
                self.assertEqual("tree_sha256" in run, cand == loop.ARM)
                for decision in run["decisions"]:
                    self.assertEqual(decision["receipt"]["arm"], cand)
                    self.assertEqual(decision["receipt"]["settings_digest"], run["settings_digest"])
                direct = matrix._couple(panel[ref], panel[cand].copy())
                self.assertTrue(direct.coupled_through_divergence)
                self.assertIsNone(direct.first_divergence_tick)

    def test_b0_reference_digest_must_match_its_own_worker_reset_when_present(self):
        rows = self._drive_batch(["B0", "B0_emg"], regimes="N")
        base, emg = rows["B0"][0], rows["B0_emg"][0]
        base["run"]["settings_digest"] = emg["run"]["settings_digest"]
        with self.assertRaisesRegex(ValueError, "B0 worker settings_digest"):
            matrix._verify_shared_prefix([base, emg], False, False, "B0", "B0_emg")
        del base["run"]["settings_digest"]
        with self.assertRaisesRegex(ValueError, "B0 reference requires worker settings_digest"):
            matrix._verify_shared_prefix([base, emg], False, False, "B0", "B0_emg")

    def test_scene_contact_does_not_mask_ego_floor_drop(self):
        class FakeLog:
            def __init__(self, hits):
                self._hits = list(hits)

            def drain(self):
                return None

            def snapshot(self):
                return list(self._hits)

        loc = SimpleNamespace(x=0., y=0., z=-3., distance=lambda other: 0.)
        ego = SimpleNamespace(get_transform=lambda: SimpleNamespace(location=loc),
                              get_velocity=lambda: SimpleNamespace(z=-5.4))
        wp = SimpleNamespace(transform=SimpleNamespace(location=SimpleNamespace(x=0., y=0., z=0.)))
        ep = SimpleNamespace(
            ego=ego, path=[wp], frame=20,
            run=dict(actors=dict(rear=7, van=9), collisions=[], scene_contacts=[],
                     timeline=dict(observation_start_frame=10)),
            log=FakeLog([]),
            scene_logs=dict(rear=FakeLog([dict(frame=18, other_actor_id=9)])),
        )
        with self.assertRaisesRegex(RuntimeError, "ego floor-drop with concurrent scene contact"):
            matrix._check_ego_floor(ep, 10)
        self.assertEqual(len(ep.run["scene_contacts"]), 1)
        self.assertEqual(ep.run["collisions"], [])

    def test_canonical_largemap_calibration_fails_closed_on_contact(self):
        root = dict(root_id=0, town="Town11", mechanism="occ_ped_dart", sign=1,
                    adjacent_m=3., emergence_m=4., route=[(0., 0., 0.)] * 26,
                    rotations=[(0., 0., 0.)] * 26, lane_widths=[3.5] * 26)
        args = SimpleNamespace(follower_cohort="continuous_gap_delayed", prehistory_s=0., tm_port=8000)

        @contextmanager
        def fake_episode(carla, client, world, a, r, run, transparent_cache=None):
            run["collisions"].append(dict(frame=5, other_actor_id=2))
            yield SimpleNamespace(frame=5)

        with patch.object(matrix, "_episode", side_effect=fake_episode), \
                patch.object(matrix, "_setup"), \
                patch.object(matrix, "_corridor_observation", return_value=(step(0), set())):
            with self.assertRaisesRegex(RuntimeError, "canonical largemap t=0 calibration"):
                matrix._canonical_largemap_t0(None, None, SimpleNamespace(), args, root, "E", "exogenous",
                                              {}, "d" * 64, dict(arm="B0"), {})

    def test_visible_emergency_falls_back_and_retries_only_before_applied_divergence(self):
        request = matrix.WorkerProcessClient.request
        commands = []

        def record(worker, message):
            reply = request(worker, message)
            if reply.get("arm") == "B0_emg":
                commands.append(message["cmd"])
            return reply

        def drift(e, i):
            return e.run["config"]["arm"] == "B0_emg" and (i == 73 or i == 36 and not e.run["physx_t0_retries"])

        with patch.object(matrix.WorkerProcessClient, "request", record):
            rows = self._drive_batch(["B0", "B0_emg"], drift=drift)
        self.assertEqual(commands, ["reset"] + ["step", "feedback"] * 71 + ["step"] +
                         ["reset"] + ["step", "feedback"] * 36 + ["reset"] + ["step", "feedback"] * 87)
        self.assertEqual(self.events, [("episode", 0, "B0")] + [("episode", 0, "B0_emg")] * 2)
        base, emg = rows["B0"][0], rows["B0_emg"][0]
        run = emg["run"]
        self.assertNotIn("shared_prefix_execution", run)
        self.assertEqual((emg["status"], run["physx_t0_retries"]), ("PASS", 1))
        self.assertEqual(run["discarded_retry_attempts"], [dict(
            attempt=0, reason="pre-divergence B0 observation mismatch at tick 36", ticks=36, collisions=0,
            t0_observation_diff=matrix._t0_observation_diff(
                step(36, gap=None), step(36, gap=None, v=DRIFT_SPEED)))])
        self.assertEqual(run["decisions"][71]["receipt"]["arbitration_reason"], "visible_emergency")
        self.assertNotEqual(run["decisions"][73]["observation"], base["run"]["decisions"][73]["observation"])
        panels, _, _, _ = matrix._load_panels([[base, emg]], iter_rows=iter)
        self.assertEqual(panels["0", "E", "exogenous"]["B0_emg"]["coupling"].first_divergence_tick, 71)

    def test_tree_keeps_emergency_reference_after_diverging_from_b0(self):
        def drift(e, i):
            return e.run["config"]["arm"] == loop.ARM and i == 73 and not e.run["physx_t0_retries"]

        # Force live collection. The PASS tree and emergency worker both brake at tick 71.
        with patch.object(matrix, "_try_shared_prefix_reuse", return_value=None):
            rows = self._drive_batch(["B0", "B0_emg", loop.ARM], drift=drift)
        run = rows[loop.ARM][0]["run"]
        attempt, = run["discarded_retry_attempts"]
        self.assertEqual(attempt["reason"], "pre-divergence B0_emg observation mismatch at tick 73")
        self.assertEqual((attempt["ticks"], len(run["decisions"])), (73, 87))

    def test_retry_requires_exact_applied_feedback_even_when_coupling_ignores_gear(self):
        def drift(e, i):
            if e.run["config"]["arm"] != "B5":
                return False
            if i == 1:
                e.ego.get_control = lambda: SimpleNamespace(**dict(vars(e.ego.control), gear=e.ego.control.gear + 1))
            elif i == 2:
                e.ego.get_control = lambda: e.ego.control
            return i == 36

        rows = self._drive_batch(["B0", "B5"], regimes="N", drift=drift)
        base, trial = (rows[arm][0]["run"] for arm in ("B0", "B5"))
        a, b = (run["decisions"][1]["receipt"]["u_applied"] for run in (base, trial))
        self.assertFalse(matrix._control_diverged(a, b))
        self.assertNotEqual(a["gear"], b["gear"])
        self.assertEqual((trial["physx_t0_retries"], len(trial["decisions"])), (0, 87))

    def test_mismatch_after_recorded_or_pending_collision_finishes_unsafe(self):
        hit = dict(frame=135, actor_id=1, other_actor_id=3)

        def drift(e, i):
            if e.run["config"]["arm"] == "B0" or i != 36:
                return False
            if e.run["config"]["arm"] == "B5":
                e.run["collisions"].append(hit)
            else:
                e.log = matrix.fixtures.CollisionLog("late hit")
                e.log.events.append(dict(frame=99, other_actor_id=0))
                e.log.drain = Mock(side_effect=lambda: e.log.events.append(hit))
            return True

        rows = self._drive_batch(["B0", "B0_emg", "B5"], drift=drift)
        for arm in ("B0_emg", "B5"):
            row, = rows[arm]
            self.assertEqual((row["status"], row["safe"], row["metrics"]["ticks"]), ("PASS", False, 87))
            self.assertEqual(row["run"]["collisions"], [hit])
            self.assertEqual(row["run"]["physx_t0_retries"], 0)
            self.assertNotIn("discarded_retry_attempts", row["run"])

    def test_rechecking_both_logs_preserves_each_callback_once(self):
        ego, rear = (matrix.fixtures.CollisionLog(role) for role in ("ego", "rear"))
        ego.drain, rear.drain = Mock(), Mock()
        run = dict(actors=dict(ego=1, van=2, rear=4))
        e = SimpleNamespace(run=run, log=ego, scene_logs={"rear": rear})
        ego.events.append(dict(frame=99, actor_id=1, other_actor_id=0))
        self.assertFalse(matrix._has_observed_contact(e, 100))
        hit = dict(frame=100, actor_id=1, other_actor_id=2)
        ego.events.append(hit)
        rear.events.append(dict(hit, actor_id=4))
        self.assertTrue(matrix._has_observed_contact(e, 100))
        ego.events.append(dict(hit))
        self.assertTrue(matrix._has_observed_contact(e, 100))
        self.assertEqual(run["collisions"], [hit, hit])
        self.assertEqual(run["scene_contacts"], [
            dict(hit, actor_id=4, actor_role="rear", other_role="van", raw_event_count=1)])

    def test_rear_van_contact_prevents_prefix_retry_even_without_ego_collision(self):
        hit = dict(frame=135, actor_id=4, other_actor_id=2)
        contact = dict(hit, actor_role="rear", other_role="van", raw_event_count=1)

        def drift(e, i):
            if e.run["config"]["arm"] == "B0" or i != 36:
                return False
            if e.run["config"]["arm"] == "B5":
                e.run["scene_contacts"].append(contact)
            else:
                log = matrix.fixtures.CollisionLog("rear")
                log.events.append(dict(frame=99, actor_id=4, other_actor_id=0))
                log.drain = Mock(side_effect=lambda: log.events.append(hit))
                e.scene_logs = {"rear": log}
            return True

        with patch.object(matrix, "_try_shared_prefix_reuse", return_value=None):
            rows = self._drive_batch(["B0", "B0_emg", "B5"], regimes="R", drift=drift)
        for arm in ("B0_emg", "B5"):
            row, = rows[arm]
            run = row["run"]
            self.assertEqual((row["status"], row["metrics"]["ticks"], run["physx_t0_retries"]), ("PASS", 87, 0))
            self.assertEqual(run["collisions"], [])
            self.assertEqual(run["scene_contacts"], [contact])
            self.assertEqual(run["timeline"]["first_scene_collision_frame"], hit["frame"])
            self.assertNotIn("discarded_retry_attempts", run)

    def test_pending_ego_collision_at_frozen_t0_mismatch_is_preserved(self):
        hit = dict(frame=100, actor_id=1, other_actor_id=2)

        def drift(e, i):
            if e.run["config"]["arm"] != "B5" or i != 0:
                return False
            e.log = matrix.fixtures.CollisionLog("ego")
            e.log.drain = Mock(side_effect=lambda: e.log.events.append(hit))
            return True

        with self.assertRaisesRegex(RuntimeError, "t=0 observation.*recorded contact"):
            self._drive_batch(["B0", "B5"], drift=drift)
        self.assertEqual(self.events, [("episode", 0, "B0"), ("episode", 0, "B5")])
        row, = matrix.iter_jsonl(self.folder / "B5.jsonl.gz")
        run = row["run"]
        self.assertEqual((row["status"], run["physx_t0_retries"], run["decisions"]), ("FAIL", 0, []))
        self.assertEqual(run["collisions"], [hit])
        self.assertTrue(run["t0_observation_diff"])
        self.assertNotIn("discarded_retry_attempts", run)

    def test_scene_contact_arriving_at_close_blocks_retry(self):
        episode = self._episode
        contact = dict(frame=100, actor_role="rear", other_role="van")

        @contextmanager
        def late_contact(*args, **kwargs):
            with episode(*args, **kwargs) as e:
                try:
                    yield e
                finally:
                    e.run["scene_contacts"].append(contact)

        rollout = Mock(side_effect=matrix._PhysXT0Mismatch("late callback"))
        with patch.object(self, "_episode", late_contact), self.assertRaises(matrix._PhysXT0Mismatch):
            self._collect(*self._batch(["B5"]), "--regimes", "R", rollout=rollout)
        rollout.assert_called_once()
        row, = matrix.iter_jsonl(self.folder / "B5.jsonl.gz")
        self.assertEqual(row["status"], "FAIL")
        self.assertEqual(row["run"]["scene_contacts"], [contact])
        self.assertNotIn("discarded_retry_attempts", row["run"])

    def test_rollout_drops_prefix_when_setup_verifies_different_triggers(self):
        def setup(e):
            if e.run["config"]["arm"] == "B5":
                e.run["verified_transparent_triggers"] = [
                    dict(point=[1., 2., 3.], camera_dist_m=5., rendered_depth_m=10.)]

        def drift(e, i):
            return e.run["config"]["arm"] == "B5" and i == 36

        with patch.object(matrix, "_rollout", wraps=matrix._rollout) as rollout:
            rows = self._drive_batch(["B0", "B5"], regimes="N", drift=drift, on_setup=setup)
        (name, _, triggers), = rollout.call_args.kwargs["prefix_refs"]
        self.assertEqual((name, triggers), ("B0", []))
        run = rows["B5"][0]["run"]
        self.assertNotEqual(run["verified_transparent_triggers"], triggers)
        self.assertEqual((run["physx_t0_retries"], len(run["decisions"])), (0, 87))
        self.assertNotIn("discarded_retry_attempts", run)

    def test_corridor_transitions_town11_calibration_and_frozen_shard(self):
        cases = [("Town11", "one"), ("Town11", "one"), ("Town11", "two"), ("Town13", "two"),
                 ("Town13", None), ("Town13", None), ("Town15", None)]
        self.roots = [dict(root_id=i, town=town, mechanism="occ_ped_dart",
                           **({"corridor_uid": uid} if uid else {})) for i, (town, uid) in enumerate(cases)]
        path = self.folder / "base.jsonl"
        self._collect("--out-jsonl", str(path), "--arms", "B0,B5")
        expected = []
        for i in range(7):
            if i in (0, 2, 3, 4, 5):
                expected.append(("warm", i))
            if i != 6:
                expected.append(("canonical", i))
            expected.extend([("episode", i, "B0"), ("episode", i, "B5")])
        self.assertEqual(self.events, expected)
        # Replaying against a stabilized B0 reference preserves corridor stabilization.
        self._collect("--out-jsonl", str(self.folder / "stabilized_replay.jsonl"), "--arms", "B0",
                      "--t0-reference-jsonl", str(path))
        expected_stabilized = []
        for i in range(7):
            if i in (0, 2, 3, 4, 5):
                expected_stabilized.append(("warm", i))
            expected_stabilized.append(("episode", i, "B0"))
        self.assertEqual(self.events, expected_stabilized)
        # Replaying against a legacy unstabilized B0 reference skips corridor stabilization.
        legacy_ref = self.folder / "legacy_ref.jsonl"
        legacy_rows = []
        for row in matrix.iter_jsonl(path):
            if row["arm"] == "B0":
                row["run"].pop("largemap_origin_stabilized", None)
                legacy_rows.append(matrix.encode_msg(row))
        legacy_ref.write_text("".join(legacy_rows))
        self._collect("--out-jsonl", str(self.folder / "legacy.jsonl"), "--arms", "B0",
                      "--t0-reference-jsonl", str(legacy_ref))
        self.assertEqual(self.events, [("episode", i, "B0") for i in range(7)])

    def test_batch_order_live_reuse_telemetry_and_reordered_resume(self):
        batch = self._batch(["B5", loop.ARM, "B0_emg", "B0"], telemetry=True) + ["--include-lane-geometry"]
        output = self._collect(*batch)
        self.assertEqual([line.split()[0].split("/")[-1] for line in output.splitlines()],
                         ["B0", "B0_emg", "B5", loop.ARM] * 2)
        self.assertEqual(output.count("PASS safe=True [shared-prefix=B0]"), 2)
        self.assertEqual(output.count("PASS safe=True [shared-prefix=B0_emg]"), 2)
        self.assertEqual(self.events, [("episode", i, arm) for i in (0, 1) for arm in ("B0", "B5")])
        self.assertEqual(self.prefixes, [("B0", []), ("B5", ["B0"])] * 2)
        tree = self.folder / "HEGEL_TREE.jsonl.gz"
        ref = self.folder / "B0_emg.jsonl.gz"
        original = list(matrix.iter_jsonl(tree))
        references = list(matrix.iter_jsonl(ref))
        self.assertEqual(len(original), len(references))
        for row, emg in zip(original, references):
            self.assertNotEqual(row["attempt_uid"], emg["attempt_uid"])
            self.assertNotEqual(row["episode_uid"], emg["episode_uid"])
            self.assertEqual(row["run"]["shared_prefix_execution"]["verified_ticks"], len(emg["run"]["decisions"]))
        for sidecar in matrix.SIDECARS:
            rows = list(matrix.iter_jsonl(self.folder / "sidecars" / sidecar))
            if sidecar == "decision_sidecar.jsonl":
                self.assertEqual([(r["attempt_uid"], r["trace_digest"]) for r in rows],
                                 [(r["attempt_uid"], d["receipt"]["trace_digest"])
                                  for r in original for d in r["run"]["decisions"]])
            else:
                self.assertEqual([r["attempt_uid"] for r in rows], [r["attempt_uid"] for r in original])
        tree.write_bytes(b"")
        ref.write_bytes(gzip.compress("".join(map(matrix.encode_msg, reversed(references))).encode()))
        self.assertNotIn("[shared-prefix=", self._collect(*batch, "--resume"))
        self.assertEqual(self.events, [("episode", i, loop.ARM) for i in (0, 1)])
        self.assertEqual(self.prefixes, [(loop.ARM, [])] * 2)
        self.assertEqual([r["root_id"] for r in matrix.iter_jsonl(tree)], [0, 1])
        self.assertEqual(self._collect(*batch, "--resume"), "")

    def test_resume_uses_only_comparators_completed_in_this_collection(self):
        # Root 0 stopped after B0_emg, root 1 after B0, and root 2 has no saved rows.
        self.roots.append(dict(self.roots[0], root_id=2))
        self._collect(*self._batch(["B0", "B0_emg"]), "--roots", "0")
        self._collect(*self._batch(["B0"]), "--roots", "1", "--resume")
        batch = self._batch(["B0", "B0_emg", "B5", loop.ARM])
        output = self._collect(*batch, "--resume")
        self.assertEqual(self.events, [
            ("episode", 0, "B5"), ("episode", 0, loop.ARM),
            ("episode", 1, "B0_emg"), ("episode", 1, "B5"),
            ("episode", 2, "B0"), ("episode", 2, "B5")])
        self.assertEqual(self.prefixes, [
            ("B5", []), (loop.ARM, []), ("B0_emg", []), ("B5", []), ("B0", []), ("B5", ["B0"])])
        self.assertEqual(output.count("[shared-prefix=B0]"), 1)
        self.assertEqual(output.count("[shared-prefix=B0_emg]"), 2)
        for arm, expected in (("B0_emg", ["B0", None, "B0"]), (loop.ARM, [None, "B0_emg", "B0_emg"])):
            rows = list(matrix.iter_jsonl(self.folder / (arm + ".jsonl.gz")))
            self.assertEqual([row["root_id"] for row in rows], [0, 1, 2])
            self.assertEqual([row["run"].get("shared_prefix_execution", {}).get("reference_arm")
                              for row in rows], expected)

    def test_opt_out_runs_all_arms_in_priority_order(self):
        self.assertFalse(_args().no_shared_prefix_reuse)
        batch = self._batch([loop.ARM, "B5", "B0_emg", "B0"])
        with patch.object(matrix, "_try_shared_prefix_reuse") as reuse:
            output = self._collect(*batch, "--no-shared-prefix-reuse")
        reuse.assert_not_called()
        self.assertFalse(any(refs for _, refs in self.prefixes))
        self.assertNotIn("shared-prefix", output)
        self.assertEqual(self.events, [("episode", i, arm) for i in (0, 1)
                                       for arm in ("B0", "B0_emg", loop.ARM, "B5")])

    def test_single_shard_never_shares_the_emergency_rollout(self):
        plan = _plan(self.folder)
        with patch.object(matrix, "_try_shared_prefix_reuse") as reuse:
            self._collect("--out-jsonl", str(self.folder / "ordinary.jsonl"), "--arms", "B0_emg,HEGEL_TREE",
                          "--tree-json", str(plan.args.tree_json), "--leaf-support-json", str(plan.args.leaf_support_json))
        reuse.assert_not_called()
        self.assertFalse(any(refs for _, refs in self.prefixes))
        self.assertEqual(self.events, [("episode", i, arm) for i in (0, 1) for arm in ("B0_emg", loop.ARM)])

    def test_single_tree_retries_live_b0_prefix_only_before_applied_divergence(self):
        base, = self._drive_batch(["B0"])["B0"]
        tree = _plan(self.folder).args
        output = self.folder / "tree.jsonl"

        def drift(e, i):
            # The tree brakes at tick 71. Later observations may differ from B0.
            return i == 73 or (i == 36 and not e.run["physx_t0_retries"])

        rollout = Mock(wraps=matrix._rollout)
        with self._scripted_world("E", drift), patch.object(matrix, "_try_shared_prefix_reuse") as reuse:
            self._collect("--arms", loop.ARM, "--tree-json", str(tree.tree_json),
                          "--leaf-support-json", str(tree.leaf_support_json), "--out-jsonl", str(output),
                          "--t0-reference-jsonl", str(self.folder / "B0.jsonl.gz"), rollout=rollout)
        reuse.assert_not_called()
        self.assertEqual(self.events, [("episode", 0, loop.ARM)] * 2)
        for attempt in rollout.call_args_list:
            self.assertEqual(attempt.kwargs["prefix_refs"], [
                ("B0", base["run"]["decisions"], base["run"]["verified_transparent_triggers"])])
        row, = matrix.iter_jsonl(output)
        run = row["run"]
        self.assertEqual((row["status"], run["physx_t0_retries"], len(run["decisions"])), ("PASS", 1, 87))
        self.assertNotIn("shared_prefix_execution", run)
        self.assertEqual(run["discarded_retry_attempts"], [dict(
            attempt=0, reason="pre-divergence B0 observation mismatch at tick 36", ticks=36, collisions=0,
            t0_observation_diff=matrix._t0_observation_diff(
                step(36, gap=None), step(36, gap=None, v=DRIFT_SPEED)))])
        self.assertNotEqual(run["decisions"][73]["observation"], base["run"]["decisions"][73]["observation"])

    def test_external_b0_never_authorizes_emergency_reuse_or_duplicates_a_live_b0(self):
        self.roots = self.roots[:1]
        ref = self.folder / "external.jsonl"
        self._collect("--arms", "B0", "--out-jsonl", str(ref))
        with patch.object(matrix, "_try_shared_prefix_reuse") as reuse:
            self._collect("--arms", "B0_emg,B5", "--out-jsonl", str(self.folder / "live.jsonl"),
                          "--t0-reference-jsonl", str(ref))
        reuse.assert_not_called()
        self.assertEqual(self.prefixes, [("B0_emg", ["B0"]), ("B5", ["B0"])])
        self._collect(*self._batch(["B0", "B5"]), "--t0-reference-jsonl", str(ref))
        self.assertEqual(self.prefixes, [("B0", []), ("B5", ["B0"])])

    def test_external_b0_keeps_t0_only_when_ineligible_or_disabled(self):
        base, = self._drive_batch(["B0"])["B0"]
        first = base["run"]["decisions"][0]["observation"]
        tree = _plan(self.folder).args
        ref = self.folder / "external.jsonl"
        for case in ("observation_only", "no_seal", "no_snapshots", "versions", "source_manifest_digest", "disabled"):
            with self.subTest(case=case):
                row = deepcopy(base)
                if case == "observation_only":
                    row["run"]["decisions"] = [dict(observation=first)]
                    row.pop("metrics")
                elif case == "no_seal":
                    row.pop("seal")
                elif case == "no_snapshots":
                    row["run"].pop("snapshots")
                elif case == "versions":
                    row["run"]["versions"] = dict(VERSIONS, server="0.9.14")
                elif case == "source_manifest_digest":
                    row["run"]["source_manifest_digest"] = "e" * 64
                ref.write_text(matrix.encode_msg(row))
                flags = ["--no-shared-prefix-reuse"] if case == "disabled" else []
                rollout = Mock(wraps=self._rollout)
                with patch.object(matrix, "_try_shared_prefix_reuse") as reuse:
                    self._collect("--arms", loop.ARM, "--tree-json", str(tree.tree_json),
                                  "--leaf-support-json", str(tree.leaf_support_json),
                                  "--out-jsonl", str(self.folder / (case + ".jsonl")),
                                  "--t0-reference-jsonl", str(ref), *flags, rollout=rollout)
                reuse.assert_not_called()
                rollout.assert_called_once()
                self.assertEqual(rollout.call_args.kwargs["expected_t0_obs"], matrix.encode_msg(first))
                self.assertFalse(rollout.call_args.kwargs.get("prefix_refs"))

    def test_divergence_resets_worker_and_runs_full_episode(self):
        self.roots = self.roots[:1]
        batch = self._batch([loop.ARM, "B0_emg", "B0"])
        request = matrix.WorkerProcessClient.request
        workers = []

        def diverge_once(worker, message):
            reply = request(worker, message)
            if message["cmd"] == "step" and reply["arm"] == loop.ARM:
                workers.append(worker)
                if len(workers) == 1:
                    reply["u_selected"]["gear"] += 1
            return reply

        with patch.object(matrix.WorkerProcessClient, "request", diverge_once):
            self.assertNotIn("[shared-prefix=B0_emg]", self._collect(*batch))
        self.assertEqual(self.events, [("episode", 0, "B0"), ("episode", 0, loop.ARM)])
        self.assertEqual(self.prefixes[-1], (loop.ARM, ["B0", "B0_emg"]))
        row, = matrix.iter_jsonl(self.folder / "HEGEL_TREE.jsonl.gz")
        self.assertEqual(len(workers), 1 + len(row["run"]["decisions"]))
        self.assertIs(workers[0], workers[1])
        self.assertEqual(row["status"], "PASS")
        self.assertNotIn("shared_prefix_execution", row["run"])

    def test_resumed_emergency_cannot_override_frozen_t0(self):
        self.roots = self.roots[:1]
        self._collect(*self._batch(["B0_emg"]))
        frozen = self.folder / "external.jsonl"
        frozen.write_text(matrix.encode_msg(dict(root_id=0, regime="E", timing="exogenous", arm="B0",
                                                  status="PASS", run=dict(decisions=[dict(observation=step(v=12.))]))))
        rollout = Mock(side_effect=matrix._PhysXT0Mismatch("t=0 mismatch"))
        with patch.object(matrix, "MAX_T0_RETRIES", 1), self.assertRaises(matrix._PhysXT0Mismatch):
            self._collect(*self._batch(["B0_emg", loop.ARM]), "--resume", "--t0-reference-jsonl", str(frozen),
                          rollout=rollout)
        self.assertEqual(self.events, [("episode", 0, loop.ARM)])
        self.assertEqual(rollout.call_args.kwargs["expected_t0_obs"], matrix.encode_msg(step(v=12.)))
        self.assertFalse(rollout.call_args.kwargs.get("prefix_refs"))
        row, = matrix.iter_jsonl(self.folder / "HEGEL_TREE.jsonl.gz")
        self.assertEqual(row["status"], "FAIL")
        self.assertNotIn("shared_prefix_execution", row["run"])

    def test_geometry_checks_every_tick_and_excludes_special_execution(self):
        plan = _plan(self.folder)
        entry = plan.args
        pool = Mock()
        ref = dict(arm="B0_emg", status="PASS", run=dict(decisions=[]))

        def reuse():
            return matrix._try_shared_prefix_emg_reuse(
                entry, self.roots[0], "tree", "E", "exogenous", plan, ref, VERSIONS, "", pool)

        self.assertIsNone(reuse())
        for option in (dict(include_lane_geometry=True), dict(lane_verifier_version="actual_v1"),
                       dict(library_version="v3")):
            entry.include_lane_geometry = option.get("include_lane_geometry", False)
            with patch.dict(plan.config, option):
                for key in LANE:
                    with self.subTest(option=option, missing=key):
                        partial = _observation(True)
                        del partial["ego"][key]
                        ref["run"]["decisions"] = [dict(observation=_observation(True)), dict(observation=partial)]
                        self.assertIsNone(reuse())
        ref["run"]["decisions"] = [dict(observation=_observation())]
        with patch.dict(plan.config, continuation_policy="PASS"):
            self.assertIsNone(reuse())
        with patch.object(entry, "probe_builder", Mock(), create=True):
            self.assertIsNone(reuse())
        ref["status"] = "FAIL"
        self.assertIsNone(reuse())
        pool.acquire.assert_not_called()

    def test_t0_reference_still_stabilizes_largemap_origin_once_per_corridor(self):
        self.roots = [
            dict(self.roots[0], root_id=0, town="Town13", corridor_uid="c0"),
            dict(self.roots[0], root_id=1, town="Town13", corridor_uid="c0"),
            dict(self.roots[0], root_id=2, town="Town13", corridor_uid="c1"),
        ]
        frozen = self.folder / "b0_t13.jsonl"
        frozen.write_text("".join(
            matrix.encode_msg(dict(root_id=i, regime="E", timing="exogenous", arm="B0",
                                   status="PASS", run=dict(largemap_origin_stabilized=True,
                                                           decisions=[dict(observation=_observation())])))
            for i in range(3)
        ))
        plan = _plan(self.folder)
        self._collect(
            "--out-jsonl", str(self.folder / "tree_t13.jsonl"), "--arms", loop.ARM,
            "--tree-json", str(plan.args.tree_json), "--leaf-support-json", str(plan.args.leaf_support_json),
            "--t0-reference-jsonl", str(frozen),
        )
        self.assertEqual([ev for ev in self.events if ev[0] == "warm"], [("warm", 0), ("warm", 2)])

    def test_continuations_stabilize_largemap_origin_per_corridor_and_reset_across_towns(self):
        plan = _plan(self.folder)
        tree_raw = plan.args.tree_json.read_bytes()
        tree_sha = matrix.make_packet_digest(matrix.decode_msg(tree_raw))
        r0 = dict(self.roots[0], root_id=0, town="Town12", corridor_uid="c0", family_uid="f0", partition="discover", prehistory_s=3.5)
        r1 = dict(self.roots[0], root_id=1, town="Town12", corridor_uid="c0", family_uid="f0", partition="discover", prehistory_s=3.5)
        r2 = dict(self.roots[0], root_id=2, town="Town13", corridor_uid="c0", family_uid="f1", partition="discover", prehistory_s=3.5)
        manifest = dict(schema="dev-roots/2", sha256="a" * 64, prehistory_s=3.5, scenarios=[r0, r1, r2])
        manifest_path = self.folder / "m.json"
        manifest_path.write_text(json.dumps(manifest))
        receipt0 = dict(node_path="", raw_route_status="PASS", route_status="PASS", raw_mask=[], mask=[],
                        wait_mode="full_wait", support_digest=plan.seal["settings"]["leaf_support_sha256"],
                        discover_prior_probe=False, observation_digest="d0", monitor_record={"monitor_version": "legacy_v0"},
                        **{k: plan.seal["settings"].get(k, "x") for k in matrix._TREE_AUTHORITY_FIELDS})
        trace = [dict(frame=1, applied_frame=2, observation=_observation(), receipt=receipt0)]
        reqs = [
            dict(partition="discover", root_id=r["root_id"], regime="E", timing="exogenous",
                 anchor_tick=0, world_id=f"{r['root_id']}/E/exogenous/0", library_version="v2",
                 tree_sha256=tree_sha, continuation_leaf_path="", policies=["PASS"],
                 anchor_trace_decisions=trace)
            for r in (r0, r1, r2)
        ]
        req_path = self.folder / "cont_req.json"
        req_path.write_text(json.dumps(dict(partition="discover", requests=reqs)))
        out_path = self.folder / "cont_out.jsonl"
        warms = []

        def fake_warm(api, world, root, entry):
            warms.append((root["town"], root["root_id"]))

        args = SimpleNamespace(
            continuation_request_json=req_path, continuation_out_jsonl=out_path,
            regimes="E", partition="discover", anchor_version=None,
            manifest_criticality_v1=None, manifest_v2=manifest_path,
            tree_json=plan.args.tree_json, leaf_support_json=plan.args.leaf_support_json,
            official_xmls=[], roots="0-2", monitor_version=None, wait_mode="full_wait",
            wait_mode_explicit=False, library_version="v2", lane_verifier_version="legacy",
            lane_verifier_version_explicit=True, conditional_recovery=False,
            rear_mode="hard_stop_legacy", clean_projection=False, action_consistent=False,
            prior_model_json=None, require_prior_digest=None, allow_learned_residual=False,
            discover_prior_probe=False, worker_python=sys.executable, follower_cohort="irreversible_legacy",
            prehistory_s=3.5, host="127.0.0.1", port=20000, tm_port=8000,
            no_rendering_rollout=True, corridor_triggers_cache=None, require_cached_triggers=False,
            include_lane_geometry=False, smoke_jsonl=[],
        )

        class StopAfterWarm(RuntimeError):
            pass

        def stop_episode(*a, **kw):
            if len(warms) >= 2:
                raise StopAfterWarm()
            raise matrix._PhysXT0Mismatch("skip")

        with patch.multiple(
            matrix,
            _v2_manifest=Mock(return_value=manifest),
            _partition_roots=Mock(return_value=[r0, r1, r2]),
            _verify_incumbent=Mock(),
            _connect=Mock(return_value=(None, None, VERSIONS)),
            _load_rollout_town=Mock(return_value=SimpleNamespace()),
            _stabilize_largemap_origin=fake_warm,
            _episode=Mock(side_effect=stop_episode),
            MAX_T0_RETRIES=1,
        ):
            with self.assertRaises(matrix._PhysXT0Mismatch):
                matrix._run_continuations(args)
        # First job (Town12, root 0) warmed immediately before episode ran.
        self.assertEqual(warms, [("Town12", 0)])

        # Now run all 3 jobs cleanly through warm tracking by mocking rollout + finalize + trace checks.
        warms.clear()
        if out_path.exists():
            out_path.unlink()
        fake_rec = matrix.bank.ContinuationRecord("w", "f0", 0, "0" * 64, "PASS", status="FEASIBLE", loss=0., acceptable=True)

        @contextmanager
        def ok_episode(api, client, world, a, root, run):
            run["decisions"] = [dict(frame=1, applied_frame=2, observation=_observation(),
                                     receipt=dict(receipt0, continuation_policy="PASS"))]
            run["timeline"] = {}
            run["tree_sha256"] = tree_sha
            yield SimpleNamespace(_rear_samples=())

        with patch.multiple(
            matrix,
            _v2_manifest=Mock(return_value=manifest),
            _partition_roots=Mock(return_value=[r0, r1, r2]),
            _verify_incumbent=Mock(),
            _verify_worker_trace=Mock(),
            _connect=Mock(return_value=(None, None, VERSIONS)),
            _load_rollout_town=Mock(return_value=SimpleNamespace()),
            _stabilize_largemap_origin=fake_warm,
            _episode=ok_episode,
            _rollout=Mock(return_value=dict(legal=True, script_executed=True, completed=True,
                                            follower_tracking_ok=True, ticks=1, horizon_seconds=0.05, timeout=False)),
            _finalize_rollout=Mock(return_value=True),
            _continuation_outcome=Mock(return_value=dict(status="FEASIBLE", loss=0., acceptable=True)),
            _continuation_telemetry=Mock(return_value={}),
            _append_jsonl_row=Mock(),
        ), patch.object(matrix.bank, "build_verified_continuation_records", Mock(return_value=(fake_rec,))):
            matrix._run_continuations(args)
        # Town12 corridor c0 warmed once (root 0, reused by root 1); Town13 corridor c0 warmed once (reset on town change)!
        self.assertEqual(warms, [("Town12", 0), ("Town13", 2)])
