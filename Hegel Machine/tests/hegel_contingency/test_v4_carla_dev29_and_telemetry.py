"""Offline DEV v2 discovery, evaluator and continuation regressions."""
import ast
from collections import Counter
from contextlib import nullcontext, redirect_stdout
from copy import deepcopy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hegel_contingency import continuation_bank as bank
from hegel_contingency import dev_manifest_v2 as dev
from hegel_contingency import tree_telemetry as telemetry
from hegel_contingency.contingency_arms import UnifiedPolicyWorkerServer
from hegel_contingency.ipc_protocol import make_packet_digest, make_step


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/hegel_contingency/run_carla_dev12_matrix.py"
SPEC = importlib.util.spec_from_file_location("matrix", SCRIPT)
matrix = importlib.util.module_from_spec(SPEC)
with patch.object(sys, "path", sys.path.copy()):
    SPEC.loader.exec_module(matrix)


def official_xmls(y=-1000.):
    def xml(offset):
        return io.StringIO("<routes>" + "".join(
            '<route town="%s"><waypoint x="0" y="%s"/></route>' % (town, offset)
            for town in dev.TOWNS) + "</routes>")
    return [xml(-2000.), xml(y)]


def corridor(i, *, samples=36):
    return dict(town=dev.TOWNS[i % 4], route=[[5. * j, 50. * (i // 4), 0.] for j in range(samples)],
                rotations=[[0., 0., 0.]] * samples, lane_widths=[3.5] * samples,
                sign=1, adjacent_m=3.5, emergence_m=3.5, road_ids=[i // 4] * samples)


def design(n=29):
    return dev.build_manifest_v2([corridor(i) for i in range(n)], official_xmls=official_xmls())


class ManifestTests(unittest.TestCase):
    def test_python38_evaluator(self):
        for path in (SCRIPT, Path(dev.__file__), Path(bank.__file__), Path(telemetry.__file__)):
            with self.subTest(path=path):
                source = path.read_text(encoding="utf-8")
                tree = ast.parse(source, feature_version=(3, 8))
                self.assertNotIn("|", source)
                self.assertFalse(any(isinstance(n, (ast.BitOr, ast.Match)) for n in ast.walk(tree)))
        self.assertIs(matrix._Episode.observe, matrix.fixtures.Episode.observe)

    def test_transitive_graph_and_smoke_pins(self):
        def line(y, road, town="Town06"):
            return dict(town=town, route=[(0., y), (100., y)], road_id=road)
        # Neither endpoint of the chain is adjacent to the other. The last
        # edge is by road ID alone. Exactly 25 m and another town are disjoint.
        rows = [line(0., 1), line(40., 3), line(20., 2), line(140., 3),
                line(165., 4), line(0., 1, "Town15")]
        rows[2]["pre_inspected_smoke"] = True
        families = dev.deduplicate_corridors(rows)
        self.assertEqual(len(families), 3)
        self.assertEqual(families[0]["family_road_ids"], [1, 2, 3])
        self.assertTrue(families[0]["pre_inspected_smoke"])
        self.assertEqual(len(dev.deduplicate_corridors([corridor(i) for i in range(35)])), 29)

    def test_splits_and_every_mechanism_in_every_corridor(self):
        self.assertEqual(dev.TOWNS, ("Town06", "Town15", "Town12", "Town13"))
        for n, counts in ((29, (12, 4, 12, 1)), (28, (12, 4, 12, 0)),
                          (24, (12, 0, 12, 0)), (12, (12, 0, 0, 0))):
            with self.subTest(n=n):
                data = design(n)
                self.assertEqual(data["schema"], "dev-roots/2")
                self.assertNotEqual(data["corridor_sha256"], data["scenario_sha256"])
                rows = data["corridors"]
                self.assertEqual(len({r["family_uid"] for r in rows}), n)
                split = Counter(r["partition"] for r in rows)
                self.assertEqual(tuple(split[p] for p in dev.PARTITIONS), counts)
                self.assertEqual(dev.partition_corridors(reversed(rows)), rows)
                self.assertEqual(Counter(r["town"] for r in rows if r["partition"] == "discover"),
                                 {t: 3 for t in dev.TOWNS})
                crossed = data["scenarios"]
                self.assertEqual(len({r["variant_uid"] for r in crossed}), n * 4)
                for c in rows:
                    group = [s for s in crossed if s["corridor_uid"] == c["corridor_uid"]]
                    self.assertCountEqual([s["mechanism"] for s in group], matrix.MECHANISMS)
                    for s in group:
                        self.assertTrue(s["twin_uid"])
                        for key in ("family_uid", "partition", "town"):
                            self.assertEqual(s[key], c[key])
        rows = design()["corridors"]
        pinned = dev.partition_corridors(rows, pre_inspected_smoke=[rows[-1]["corridor_uid"]])
        self.assertEqual(pinned[0]["corridor_uid"], rows[-1]["corridor_uid"])
        self.assertEqual(pinned[0]["partition"], "discover")

    def test_ledger_is_monotone_and_scenarios_are_reverified(self):
        original = design()
        held = matrix._partition_roots(original, "unopened_confirmation")
        family = held[0]["family_uid"]
        revised = dev.reopen_confirmation_families(original, [family])
        self.assertEqual(revised["reopened_confirmation_families"], [family])
        remaining = matrix._partition_roots(revised, "unopened_confirmation")
        self.assertEqual(len(remaining), 44)
        self.assertNotIn(family, {r["family_uid"] for r in remaining})
        self.assertEqual({r["partition"] for r in revised["scenarios"] if r["family_uid"] == family},
                         {"discover"})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "sealed.json"
            dev.save_manifest_v2(path, original)
            dev.save_manifest_v2(path, revised)
            self.assertEqual(list(path.parent.iterdir()), [path])
            self.assertEqual(dev.load_manifest_v2(path, official_xmls=official_xmls()), revised)
            with self.assertRaises(ValueError):
                dev.save_manifest_v2(path, original)
            revised["scenarios"][0]["mechanism"] = "other"
            revised.pop("sha256")
            revised["sha256"] = make_packet_digest(revised)
            path.write_text(json.dumps(revised))
            with self.assertRaisesRegex(ValueError, "seal"):
                dev.load_manifest_v2(path)

    def test_firewall_includes_extension_edges_and_both_xmls(self):
        with self.assertRaisesRegex(ValueError, "upstream"):
            dev.build_manifest_v2([corridor(0, samples=35)], official_xmls=official_xmls())
        with self.assertRaises(ValueError):
            dev.build_crossed_scenarios(design(1)["corridors"], prehistory_s=3.49)
        # The extension starts 153 m from the second XML. One edge is only 147 m away.
        with self.assertRaisesRegex(ValueError, "FIREWALL_VIOLATION"):
            dev.build_manifest_v2([corridor(0)], official_xmls=official_xmls(-153.))
        for option in ("--manifest-v2", "--tree-json", "--telemetry-dir"):
            with self.assertRaisesRegex(ValueError, "FIREWALL_VIOLATION"):
                matrix.main([option, "Halos-366/forbidden", "--out-jsonl", "dev.jsonl"])
        with self.assertRaisesRegex(ValueError, "FIREWALL_VIOLATION"):
            dev.load_manifest_v2("bench2drive220/sealed.json")

    def test_discovery_marks_overlapping_legacy_smoke(self):
        def candidates(road_map, extension_points):
            self.assertEqual(extension_points, 10)
            return [corridor(0), corridor(4)]
        smoke = [dict(town="Town06", route=[(45., 53.)])]
        found = dev.discover_corridors([("Town06", object())], official_xmls(), candidate_fn=candidates,
                                       pre_inspected_smoke=smoke)
        self.assertEqual(len(found), 2)
        self.assertEqual(found[0]["route"][0], [50., 50., 0.])
        self.assertTrue(found[0]["pre_inspected_smoke"])
        self.assertEqual(len(found[0]["upstream_extension"]["route"]), 10)

    def test_cpu_manifest_cli_and_cached_clearance(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            xmls = [root / name for name in ("bench2drive220.xml", "bench2drive_0.0.4_val.xml")]
            for path, data in zip(xmls, official_xmls()):
                path.write_text(data.read())
            smoke = root / "smoke.jsonl"
            smoke.write_text(json.dumps(dict(root=dict(town="Town06", route=[[45., 0., 0.]]))))
            path = root / "dev29.json"
            args = ["--official-xmls", *map(str, xmls), "--manifest-v2", str(path),
                    "--smoke-jsonl", str(smoke)]
            with patch.object(matrix, "_xodr_map", side_effect=lambda directory, town: town), \
                    patch.object(matrix, "_v2_candidates", side_effect=lambda town, n: [
                        corridor(i) for i in range(29) if dev.TOWNS[i % 4] == town]):
                self.assertEqual(matrix.main(args + ["--xodr-root", folder]), 0)
            self.assertEqual(matrix.main(args), 0)
            data = dev.load_manifest_v2(path)
            self.assertTrue(data["corridors"][0]["pre_inspected_smoke"])
            self.assertEqual(len(matrix._partition_roots(data, "selection")), 16)
            xmls[1].write_text(official_xmls(-153.)[1].read())
            with self.assertRaisesRegex(ValueError, "FIREWALL_VIOLATION"):
                matrix.main(args)


def control(brake=0.):
    return dict(throttle=0., brake=brake, steer=0., hand_brake=False, reverse=False,
                manual_gear_shift=False, gear=1)


class ContinuationTests(unittest.TestCase):
    def test_prefix_is_bitwise_and_excludes_the_branch_tick(self):
        trace = [dict(tick=i, observation_digest=make_packet_digest(i), u_applied=control(),
                      controller_memory_digest=make_packet_digest(["memory", i])) for i in range(4)]
        branch = deepcopy(trace)
        branch[-1]["u_applied"]["brake"] = 1.
        digest = bank.verify_common_prefix(trace, branch, 3)
        self.assertEqual(digest, bank.verify_common_prefix(trace, trace, 3))
        self.assertEqual(len(digest), 64)
        for i in range(3):
            for field, value in (("observation_digest", "a" * 64), ("u_applied", control(-0.)),
                                 ("controller_memory_digest", "b" * 64)):
                changed = deepcopy(branch)
                changed[i][field] = value
                with self.assertRaisesRegex(ValueError, "tick %d" % i):
                    bank.verify_common_prefix(trace, changed, 3)
        with self.assertRaises(ValueError):
            bank.verify_common_prefix(trace, trace[:2], 3)

    def test_untested_cannot_prove_a_conflict(self):
        from hegel_contingency.conflict import detect_joint_conflict
        prefix = bank.verify_common_prefix([], [], 0)
        records = [bank.ContinuationRecord("w", "root", 0, prefix, "PASS", bank.FEASIBLE, 0., True)]

        def world():
            return bank.build_conflict_worlds_from_continuations(
                records, {"w": dict(group_key="frozen", rear_gap=18.)},
                lambda f: dict(tight=f["rear_gap"] < 20.))[0]
        incomplete = world()
        self.assertEqual(len(incomplete.status_by_policy), 7)
        self.assertEqual(incomplete.status_by_policy["LIGHT_ZERO_FULL"], bank.UNTESTED)
        with self.assertRaisesRegex(ValueError, "UNTESTED"):
            detect_joint_conflict([incomplete])
        records.append(bank.ContinuationRecord("w", "root", 0, "c" * 64, "LIGHT_ZERO_FULL", bank.INFEASIBLE))
        with self.assertRaisesRegex(ValueError, "prefix"):
            world()
        records.pop()
        records.extend(bank.ContinuationRecord("w", "root", 0, prefix, p, bank.INFEASIBLE)
                       for p in bank.CONTINUATION_BANK[1:])
        complete = world().to_conflict_world()
        self.assertEqual(complete.predicates, {"tight": True})
        self.assertFalse(detect_joint_conflict([complete]).joint_conflict)


class RolloutTests(unittest.TestCase):
    def simulate(self, cohort, timing="exogenous", *, seconds=3.5):
        # The ego sends a one-tick pulse at tick 8. On the next observation
        # the speed is slightly lower and the recorded brake is released.
        rear = SimpleNamespace(id=4, speed=14.)
        targets = []
        van, actor = SimpleNamespace(id=2), SimpleNamespace(id=3)
        run = dict(origin_m=0., rays=[dict(frame=0, actor_id=3, hits=[dict(van_hit=True)])])
        e = SimpleNamespace(frame=0, ego=object(), path=[], run=run, sign=1,
                            actors={"rear": rear}, gap=lambda _: 18.,
                            position=lambda a: (e.frame * .65, 0.))
        e.observe = lambda: (dict(ego=dict(accel_mps2=0., speed_mps=12.97 if e.frame == 9 else 13.)),
                             {van.id, rear.id})

        def drive(step, target_velocities):
            rear.speed = target_velocities[-1][1]
            targets.append(rear.speed)
            brake = .1 if e.frame == 8 else 0.
            e.frame += 1
            return dict(u_applied=control(brake))

        e.drive = drive
        with patch.object(matrix, "_setup", return_value=(van, actor)), \
                patch.object(matrix, "_hazard", return_value=[]), \
                patch.object(matrix, "_lane_footprint", return_value=(0., True)), \
                patch.object(matrix.fixtures, "speed", side_effect=lambda a: a.speed):
            result = matrix._rollout(e, dict(mechanism="occ_ped_dart"), "E_R", timing,
                                     follower_cohort=cohort, prehistory_s=seconds)
        self.assertTrue(result["completed"])
        self.assertTrue(result["follower_tracking_ok"])
        return run["timeline"], targets

    def test_true_prehistory_and_micro_pulse_placebo(self):
        for timing in ("exogenous", "native"):
            timeline, targets = self.simulate("continuous_gap_delayed", timing)
            self.assertEqual(timeline["prehistory_ready_frame"], 70)
            self.assertEqual(timeline["launch_frame"], 70 + 23)
            self.assertEqual(timeline["ego_brake_frame"], 8)
            self.assertIsNone(timeline["rear_stop_frame"])
            self.assertGreaterEqual(len(targets), 70 + 87)
            self.assertAlmostEqual(min(targets), 13.97)
            self.assertEqual(targets[-1], 14.)
        legacy, targets = self.simulate("irreversible_legacy", seconds=0.)
        self.assertEqual(legacy["rear_brake_frame"], 8 + 26)
        self.assertEqual(min(targets), 0.)
        _, targets = self.simulate("nonresponsive")
        self.assertEqual(set(targets), {14.})

    def test_sustained_gap_deficit_and_late_response(self):
        for cohort, ticks in (("continuous_gap_delayed", 26), ("late_attentive", 32)):
            follower = matrix._GapFollower(matrix._response_delay("R", cohort))
            speeds = [follower.step(0., 1.) for _ in range(100)]
            self.assertEqual(speeds[:ticks], [14.] * ticks)
            self.assertAlmostEqual(speeds[ticks], 13.75)
            self.assertEqual(speeds[-1], 0.)
            # Delayed release followed by 7 s of acceleration at 2 m/s².
            for _ in range(ticks + 141):
                follower.step(13., 20.)
            self.assertEqual(follower.target, 14.)

    def test_burden_cannot_improve_by_terminating_early(self):
        reference = [(0., 13.)] * 87
        stopped = [(-2., 11.)] * 12 + [(0., 0.)] * 75
        full = matrix._benign_burden(reference, stopped)
        self.assertEqual(full["nuisance_events"], 1)
        self.assertEqual(full["horizon_ticks"], 87)
        for length in (0, 10, 12, 30, 86):
            early = matrix._benign_burden(reference, stopped[:length])
            self.assertGreater(early["noncompletion_penalty_m"], 0.)
            self.assertGreaterEqual(early["speed_deficit_m"] + 1e-10, full["speed_deficit_m"])
        self.assertEqual(full, matrix._benign_burden(reference, stopped + [(0., 0.)] * 50))


def logged_tick(arm):
    config = dict(matrix.fixtures.F08_CONFIG, arm=arm, follower_tail=True)
    worker = UnifiedPolicyWorkerServer()
    worker.handle(dict(cmd="reset", config=config, mode="contingency", episode_id="fixture"))
    ego = dict(speed_mps=13., speed_limit_mps=13., lateral_offset_m=0., accel_mps2=0.,
               yaw_rad=0., curvature_inv_m=0., red_light_stop_dist_m=None)
    van = dict(gap_m=25., lateral_m=3.5, kind="occluder", speed_mps=0.)
    step = make_step(0, ego, [van], [], [], [[10., 0.]], [dict(kind="occluder", score=.75)])
    offer = worker.handle(step)
    receipt = worker.handle(dict(cmd="feedback", applied=offer["u_selected"]))
    return dict(frame=150, observation=step, receipt=receipt, offered_trace=offer["trace_digest"])


class TelemetryTests(unittest.TestCase):
    def test_diagnostic_anchors_and_causal_allowlist(self):
        episode = telemetry.build_episode_manifest(root_id=3, mechanism="adj_cut_in",
                                                   regime="N", timing="native", prehistory_s=3.5)
        tracker = telemetry.DiagnosticAnchorTracker()
        base = control()
        tick = dict(leaf_uid="leaf", owner_leaf="leaf", guard_state="ACTIVE", trigger_activate=True,
                    u_base=base, u_proposed=control(.5), u_selected=control(1.), u_applied=control(1.),
                    launch_frame=7, collisions=[dict(frame=9)], full_bank=[{"policy": "PASS"}])

        def log(i, **fields):
            return telemetry.build_decision_sidecar(episode, dict(tick, **fields), tracker,
                                                     decision_ns=i * 50_000_000, b0_applied=base)
        first = log(69)
        self.assertFalse(first["history_ready"])
        self.assertEqual(set(first["anchor_reasons"]), {
            "first_leaf_entry", "first_guard_activation", "first_trigger_crossing",
            "first_non_base_proposal", "first_divergence_from_b0", "first_emergency_brake"})
        self.assertEqual(first["full_bank"], tick["full_bank"])
        self.assertNotIn("launch_frame", first)
        self.assertNotIn("collisions", first)
        second = log(70)
        self.assertTrue(second["history_ready"])
        self.assertFalse(second["is_diagnostic_anchor"])
        self.assertNotIn("full_bank", second)
        self.assertEqual(log(71, arbitration_reason="side_blocked")["anchor_reasons"], ["first_physical_veto"])
        self.assertEqual(log(72, phase="RECOVERING")["anchor_reasons"], ["recovery_start"])
        self.assertEqual(log(73, phase="BASE")["anchor_reasons"], ["recovery_end"])

    def test_post_contact_failure_and_retry_never_erase_harm(self):
        raw = dict(frame=151, other_actor_id=7, normal_impulse=[1., 2., 3.])
        rows = []
        for arm in ("B0", "B5", "G6"):
            config = dict(matrix.fixtures.F08_CONFIG, arm=arm, follower_tail=True)
            hit = arm == "G6"
            run = dict(seed=419, actors=dict(rear=7), config=config, prior_sha256=None,
                       collisions=[raw] if hit else [], decisions=[logged_tick(arm)])
            row = dict(root_id=1, root=dict(root_id=1, family_uid="family-1"), regime="R", arm=arm,
                       mechanism="occ_ped_dart", timing="exogenous", status="PASS", safe=not hit,
                       metrics=dict(completed=not hit, follower_tracking_ok=not hit), run=run,
                       seal=matrix.policy_seal(arm, config))
            run["timeline"] = dict(rear_response_delay_s=1.3, rear_speed_error_mps=.8 if hit else 0.,
                                   rear_prebrake_error_mps=0., ego_brake_frame=None, rear_brake_frame=None)
            rows.append(row)
        failed = dict(rows[-1], status="FAIL", error="post-contact cleanup failed")
        with patch.object(matrix, "iter_jsonl", return_value=[failed] + rows), redirect_stdout(io.StringIO()):
            result = matrix.aggregate_jsonl("synthetic.jsonl")
        self.assertEqual(result["raw_contact_count"], 2)
        self.assertEqual([e["contact"] for e in result["raw_contact_harms"]], [raw, raw])
        pair, = result["arms"]["G6"]["pairs"]
        self.assertEqual(pair["root_id"], "family-1")
        self.assertTrue(pair["protected_harm"])
        self.assertFalse(pair["candidate_safe"])
        rows[-1]["run"]["posted_speed_limit_mps"] = 30. / 3.6
        with TemporaryDirectory() as temp:
            for row in (failed, rows[-1]):
                manifest = telemetry.build_episode_manifest(row)
                matrix._write_telemetry(Path(temp), manifest, row, matrix._baseline(rows[0]["run"]),
                                        sys.executable)
            episodes, decisions, outcomes = [list(matrix.iter_jsonl(Path(temp) / name))
                                              for name in matrix.SIDECARS]
        self.assertEqual(len(episodes), 2)
        self.assertEqual(episodes[0]["episode_uid"], episodes[1]["episode_uid"])
        self.assertNotEqual(episodes[0]["attempt_uid"], episodes[1]["attempt_uid"])
        for i in range(2):
            for key in telemetry.JOIN_KEYS:
                self.assertEqual(episodes[i][key], decisions[i][key])
                self.assertEqual(episodes[i][key], outcomes[i][key])
            self.assertEqual(outcomes[i]["raw_contacts"], [raw])
            self.assertTrue(outcomes[i]["raw_contact_harm"])
            self.assertEqual(outcomes[i]["posted_speed_limit_mps"], 30. / 3.6)
            self.assertEqual(outcomes[i]["controller_speed_limit_mps"], 13.)
            self.assertFalse(outcomes[i]["follower_tracking_ok"])
            self.assertEqual(len(decisions[i]["full_bank"]["evaluations"]), 97)
            self.assertEqual(outcomes[i]["fixed_horizon_burden"]["missing_trial_ticks"], 86)

    def test_recursive_seal_and_v4_cli(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            module = root / "hegel_contingency"
            for sub in ("a", "b"):
                (module / sub).mkdir(parents=True)
                (module / sub / "nested.py").write_text("x = 3")
            model = module / "a" / "tree.json"
            model.write_text('{ "schema": "hegel-tree/1", "root": {"leaf": {"mode": "PASS"}} }')
            with patch.object(matrix, "SRC", root):
                sources = matrix.policy_seal("B0", {})["sources"]
            self.assertTrue({"a/nested.py", "a/tree.json", "b/nested.py"} <= sources.keys())

            manifest = design()
            client = Mock()
            client.get_client_version.return_value = client.get_server_version.return_value = "0.9.15"
            api = SimpleNamespace(Client=lambda *_: client)

            def episode(api, client, world, args, root, run, **kwargs):
                run["prior_sha256"] = None
                if run["config"]["arm"] == "HEGEL_TREE":
                    self.assertEqual(run["config"]["tree_json_path"], str(model))
                    run["tree_sha256"] = make_packet_digest(json.loads(model.read_text()))
                    run["tree_file_sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
                return nullcontext(Mock())

            metrics = dict(script_executed=True, legal=True, completed=True, timeout=False,
                           follower_tracking_ok=True)
            with patch.dict(sys.modules, carla=api), patch.object(matrix, "_episode", side_effect=episode), \
                    patch.object(matrix, "_load_town"), patch.object(matrix, "_rollout", return_value=metrics), \
                    patch.object(matrix, "_v2_manifest", return_value=manifest), redirect_stdout(io.StringIO()):
                out = root / "matrix.jsonl"
                matrix.main(["--manifest-v2", str(root / "manifest.json"), "--partition", "selection",
                             "--roots", "0-3", "--out-jsonl", str(out), "--arms", ",".join(matrix.V4_ARMS),
                             "--tree-json", str(model), "--library-version", "v2", "--clean-projection",
                             "--action-consistent", "--rear-mode", "candidate_conditioned", "--regimes", "N",
                             "--follower-cohort", "continuous_gap_delayed", "--prehistory-s", "3.5",
                             "--telemetry-dir", str(root / "telemetry")])
            client.set_timeout.assert_called_once_with(180.)
            rows = list(matrix.iter_jsonl(out))
            self.assertEqual(len(rows), 4 * len(matrix.V4_ARMS))
            self.assertEqual({r["mechanism"] for r in rows}, set(matrix.MECHANISMS))
            self.assertEqual(len({r["family_uid"] for r in rows}), 1)
            for row in rows:
                self.assertEqual(row["root"]["partition"], "selection")
                config = row["run"]["config"]
                self.assertTrue(config["clean_projection"] and config["action_consistent"])
                self.assertEqual(config["library_version"], "v2")
                self.assertEqual(config["rear_mode"], "candidate_conditioned")
                self.assertFalse(set(config).intersection({"regime", "timing", "mechanism", "follower_cohort"}))
            self.assertEqual({p.name for p in (root / "telemetry").iterdir()}, set(matrix.SIDECARS))


if __name__ == "__main__":
    unittest.main()
