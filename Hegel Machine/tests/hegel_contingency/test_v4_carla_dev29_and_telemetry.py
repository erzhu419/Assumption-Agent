"""Offline DEV v2 discovery, evaluator and continuation regressions."""
import ast
from collections import Counter
from contextlib import contextmanager, nullcontext, redirect_stdout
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
    import evaluate_v4_engineering_screen as screen


def official_xmls(y=-1000.):
    def xml(offset, count):
        return io.StringIO("<routes>" + "".join(
            '<route town="%s"><waypoint x="%d" y="%s"/></route>' %
            (dev.TOWNS[i % len(dev.TOWNS)], i, offset) for i in range(count)) + "</routes>")
    return [xml(-2000., 220), xml(y, 4)]


def corridor(i, *, samples=36):
    return dict(town=dev.TOWNS[i % 4], route=[[5. * j, 50. * (i // 4), 0.] for j in range(samples)],
                rotations=[[0., 0., 0.]] * samples, lane_widths=[3.5] * samples,
                sign=1, adjacent_m=3.5, emergence_m=3.5, road_ids=[i // 4] * samples)


def design(n=29):
    return dev.build_manifest_v2([corridor(i) for i in range(n)], official_xmls=official_xmls())


def admitted_rounds(directory, points):
    """Write the hashed round records for the synthetic matched-budget curves."""
    rounds, first = [], None
    for k, (budget, score) in enumerate(points[1:]):
        accepted = score != points[k][1]
        status = "ADMITTED_FOR_DEV" if accepted else "NO_ADMISSIBLE_PROPOSAL"
        if accepted and first is None:
            first = budget
        area = screen.tree_promotion.compute_admitted_aulc(points[:k + 2])
        row = dict(round=k, status=status, cumulative_rollouts=budget, V_k=score, S_balanced_k=score,
                   AULC_admitted=area, time_to_first_admission=first)
        if k == 0:
            row.update(qualification_budget=1, t0_qualification=dict(status="REJECTED", safety_score=0.))
        if accepted:
            row["promotion"] = dict(status=status, S_balanced=score)
        path = screen.loop._write(directory / f"round_{k}.json", row)
        rounds.append(dict(round=k, status=status, file=path.name, sha256=screen.loop._digest(path)))
    return dict(rounds=rounds, time_to_first_admission=first, S_balanced_k=[s for _, s in points],
                AULC_admitted=area)


class ManifestTests(unittest.TestCase):
    def test_python38_evaluator(self):
        for path in (SCRIPT, Path(dev.__file__), Path(bank.__file__), Path(telemetry.__file__)):
            with self.subTest(path=path):
                source = path.read_text(encoding="utf-8")
                tree = ast.parse(source, feature_version=(3, 8))
                self.assertNotIn("|", source)
                self.assertFalse(any(isinstance(n, (ast.BitOr, ast.Match)) for n in ast.walk(tree)))
        self.assertIs(matrix._Episode.observe, matrix.fixtures.Episode.observe)

    def test_town06_highway_prehistory_uses_corridor_speed_and_keeps_raw_posting(self):
        from hegel_contingency.track_s import TrackSObservation, TrackSPlanner

        def point(x):
            return SimpleNamespace(x=x, y=0., z=0., distance=lambda other: abs(x - other.x))

        def transform(x):
            return SimpleNamespace(location=point(x), rotation=SimpleNamespace(yaw=0.),
                                   get_forward_vector=lambda: point(1.))

        e = object.__new__(matrix._Episode)
        e.run = dict(prehistory_s=3.5, config=dict(arm="B0"))
        e.ego = SimpleNamespace(get_speed_limit=lambda: 90., get_transform=lambda: transform(0.),
                                is_at_traffic_light=lambda: False, get_acceleration=lambda: point(0.),
                                get_velocity=lambda: point(13.))
        e.actors = {"ego": e.ego}
        e.api = SimpleNamespace(VehicleControl=Mock())
        e.path = [SimpleNamespace(transform=transform(x)) for x in range(0, 35, 5)]
        e.spawn, e.settle, e.tick, e.policy = Mock(), Mock(), Mock(), Mock()
        matrix._setup(e, dict(town="Town06", mechanism="occ_ped_dart", adjacent_m=3.5, emergence_m=3.5), False)
        e.origin_frame = 100
        planner = TrackSPlanner()
        for i in range(70):
            e.frame = e.origin_frame + i
            step, _ = matrix._corridor_observation(e)
            obs = TrackSObservation.from_step(step)
            self.assertEqual(planner.target_speed(obs), 13.)
            command = planner.propose(obs)
            self.assertEqual(command.throttle, 0.)
            planner.apply_feedback(command)
        self.assertEqual(e.run["posted_speed_limit_mps"], 25.)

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

    def test_xml_content_identity_counts_and_explicit_synthetic_override(self):
        tiny = '<routes><route town="Town06"><waypoint x="0" y="-1000"/></route></routes>'
        for pair, error in (([official_xmls()[0], official_xmls()[0]], "distinct"),
                            ([io.StringIO(tiny), io.StringIO(tiny)], "distinct"),
                            ([official_xmls()[0], io.StringIO(tiny)], "route counts"),
                            ([official_xmls()[1], official_xmls(-1200.)[1]], "route counts"),
                            ([official_xmls()[0], io.StringIO(" ")], "empty")):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                dev.build_manifest_v2([corridor(0)], official_xmls=pair)
        pair = [io.StringIO(tiny), io.StringIO(tiny)]
        data = dev.build_manifest_v2([corridor(0)], official_xmls=pair, allow_synthetic_xml=True)
        self.assertEqual(data["corridors"][0]["firewall"]["official_routes_checked"], 2)
        with self.assertRaisesRegex(ValueError, "empty"):
            dev.build_manifest_v2([corridor(0)], official_xmls=[io.StringIO(tiny), io.StringIO("")],
                                  allow_synthetic_xml=True)

    def test_duplicate_parsed_routes_cannot_stand_in_for_validation(self):
        xml = official_xmls()[0].read()
        routes = xml.removeprefix("<routes>").removesuffix("</routes>").split("</route>")[:-1]
        reordered = "<routes>" + "".join(r + "</route>" for r in reversed(routes)) + "</routes>"
        reordered = reordered.replace("Town06", "town6_Opt").replace('x="0"', 'x="-0.0"')
        for kind, copy in (("whitespace", xml + "\n"), ("reordered", reordered)):
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "distinct.*parsed-route"):
                dev.build_manifest_v2([corridor(0)], official_xmls=(io.StringIO(xml), io.StringIO(copy)))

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
    def trace(self):
        return [dict(tick=i, observation_digest=make_packet_digest(i), u_applied=control(),
                     controller_memory_digest=make_packet_digest(["memory", i])) for i in range(4)]

    def test_prefix_is_bitwise_and_excludes_the_branch_tick(self):
        trace = self.trace()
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

    def test_verified_records_check_every_branch_before_recording_outcomes(self):
        trace = self.trace()
        branches = {p: deepcopy(trace) for p in bank.CONTINUATION_BANK}
        outcomes = {p: dict(status=bank.INFEASIBLE) for p in branches}

        def build(tick=3):
            return bank.build_verified_continuation_records(
                trace, branches, world_id="w", root_id="root", anchor_tick=tick, outcomes=outcomes)

        with patch.object(bank, "verify_common_prefix", wraps=bank.verify_common_prefix) as verify:
            records = build()
            self.assertEqual(verify.call_count, len(branches))
        self.assertEqual({r.prefix_digest for r in records}, {bank.verify_common_prefix(trace, trace, 3)})
        with self.assertRaisesRegex(ValueError, "missing common prefix"):
            build(5)
        with patch.dict(outcomes["PASS"], prefix_digest="a" * 64):
            with self.assertRaisesRegex(ValueError, "outcome"):
                build()
        branches["FULL_ADMISSIBLE"][2]["u_applied"] = control(.5)
        with patch.object(bank, "ContinuationRecord") as constructor:
            with self.assertRaisesRegex(ValueError, "tick 2"):
                build()
            constructor.assert_not_called()

    def test_versioned_actions_and_discover_diagnoses(self):
        from hegel_contingency.tree_compile import action_masks
        from hegel_contingency.tree_revision import ResidualClass, diagnose_leaf_residuals

        pure = "PURE_LAT_AWAY_EARLY"
        self.assertIs(bank.CONTINUATION_BANK, bank.CONTINUATION_BANK_V2)
        self.assertEqual(bank.CONTINUATION_BANK_V1, tuple(p for p in bank.CONTINUATION_BANK if p != pure))
        self.assertEqual(bank.continuation_action(pure), dict(mode="PREP", dv="ZERO", lat="AWAY",
                                                             duration="EARLY", gate="STANDARD"))
        with self.assertRaises(ValueError):
            bank.continuation_action(pure, "v1")

        def world(name, policy=None, heavy=0, *, acceptable=True, **overrides):
            features = dict(group_key="leaf", partition="discover", regime="E_R", current_loss=1.,
                            library_version=version, heavy=heavy)
            features.update(overrides)
            outcomes = {p: (dict(status=bank.FEASIBLE, loss=.2, acceptable=acceptable) if p == policy
                            else dict(status=bank.INFEASIBLE)) for p in policies}
            records = bank.build_verified_continuation_records(
                self.trace(), {p: self.trace() for p in policies}, world_id=name, root_id="root",
                anchor_tick=2, outcomes=outcomes)
            predicate = Mock(return_value={})
            row, = bank.build_conflict_worlds_from_continuations(records, {name: features}, predicate)
            predicate.assert_called_once_with({"heavy": heavy})
            self.assertEqual(tuple(row.to_conflict_world().policy_states), policies)
            return row.to_revision_world(features={"heavy": heavy})

        for version, size in (("v1", 6), ("v2", 7)):
            policies = bank.continuation_policies(version)
            self.assertEqual(len(policies), size)
            for p in policies:
                action_masks(bank.continuation_action(p, version), library_version=version)
            rejected = world("a", "PASS", acceptable=False)
            self.assertEqual(rejected.target_loss, 1.)
            self.assertEqual(rejected.feasible_policies, {"PASS"})
            self.assertFalse(rejected.acceptable_policies)
            self.assertIsNone(diagnose_leaf_residuals("", [rejected]).residual_class)
            first = world("a", "PASS")
            self.assertEqual(first.acceptable_policies, {"PASS"})
            for rows, expected in (([first], ResidualClass.CLASS_A_REPLACE),
                                   ([first, world("b", "LIGHT_ZERO_FULL", 1)], ResidualClass.CLASS_B_SPLIT),
                                   ([first, world("b", "LIGHT_ZERO_FULL")], ResidualClass.CLASS_C_INFO_LIMIT),
                                   ([world("a")], ResidualClass.CLASS_D_LIBRARY_LIMIT)):
                diagnosis = diagnose_leaf_residuals("", rows)
                self.assertEqual(diagnosis.residual_class, expected)
                self.assertEqual((diagnosis.partition, diagnosis.regimes), ("discover", ("E_R",)))
                self.assertEqual(diagnosis, diagnose_leaf_residuals("", rows, library_version=version))
            for extra in (dict(partition="selection"), dict(regime="T"), dict(current_loss=float("nan"))):
                with self.assertRaises(ValueError):
                    world("sealed", **extra)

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
        for projection in (incomplete, incomplete.to_conflict_world(), incomplete.to_revision_world()):
            conflict = detect_joint_conflict([projection])
            self.assertEqual(conflict.conflict_status, "INCOMPLETE_EVIDENCE")
            self.assertFalse(conflict.joint_conflict)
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
    def simulate(self, cohort, timing="exogenous", *, seconds=3.5, impact_frame=None):
        # Unless testing impact alone, ego sends a one-tick pulse at tick 8.
        pulse = 8 if impact_frame is None else None
        rear = SimpleNamespace(id=4, speed=14.)
        targets = []
        van, actor = SimpleNamespace(id=2), SimpleNamespace(id=3)
        run = dict(origin_m=0., rays=[dict(frame=0, actor_id=3, hits=[dict(van_hit=True)])])
        e = SimpleNamespace(frame=0, ego=object(), path=[], run=run, sign=1,
                            actors={"rear": rear}, gap=lambda _: 18.,
                            position=lambda a: (e.frame * .65, 0.))
        e.observe = lambda: (dict(ego=dict(accel_mps2=0., speed_mps=12.97 if e.frame - 1 == pulse else 13.)),
                             {van.id, rear.id})

        def drive(step, target_velocities):
            rear.speed = target_velocities[-1][1]
            targets.append(rear.speed)
            brake = .1 if e.frame == pulse else 0.
            e.frame += 1
            if e.frame == impact_frame:
                rear.speed -= 4.
            return dict(u_applied=control(brake))

        e.drive = drive
        with patch.object(matrix, "_setup", return_value=(van, actor)), \
                patch.object(matrix, "_hazard", return_value=[]), \
                patch.object(matrix, "_lane_footprint", return_value=(0., True)), \
                patch.object(matrix.fixtures, "speed", side_effect=lambda a: a.speed):
            result = matrix._rollout(e, dict(mechanism="occ_ped_dart"), "E_R", timing,
                                     follower_cohort=cohort, prehistory_s=seconds)
        if impact_frame is not None:
            self.assertFalse(result["follower_tracking_ok"])
            self.assertEqual(run["timeline"]["rear_brake_frame"], impact_frame - 1)
            run.update(actors={"rear": rear.id}, collisions=[dict(frame=impact_frame, other_actor_id=rear.id)])
            matrix._finalize_rear_tracking(run, result, "E_R", e._rear_samples)
            self.assertFalse(matrix._is_safe(result, run["collisions"]))
        else:
            self.assertTrue(result["completed"])
        self.assertTrue(result["follower_tracking_ok"])
        return run["timeline"], targets

    def test_impact_speed_drop_is_not_rear_braking(self):
        for cohort in ("irreversible_legacy", "nonresponsive"):
            with self.subTest(cohort=cohort):
                timeline, targets = self.simulate(cohort, impact_frame=110)
                self.assertEqual(set(targets), {14.})
                self.assertEqual(timeline["rear_collision_frame"], 110)
                self.assertIsNone(timeline["rear_brake_frame"])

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

    def test_burden_includes_preparation_and_keeps_full_post_history_window(self):
        def motion(preparation=(), steering=(), tail=False):
            decisions = []
            for tick in range(157):
                brake = tick in preparation
                ego = dict(accel_mps2=-2. if brake else 0.,
                           speed_mps=11. if brake or tail and tick == 156 else 13.)
                applied = dict(control(.5 if brake else 0.), steer=-.2 if tick in steering else 0.)
                decisions.append(dict(observation=dict(ego=ego), receipt=dict(u_applied=applied)))
            return telemetry.reference_motion(dict(prehistory_s=3.5, decisions=decisions))

        base = motion()
        burden = matrix._benign_burden(base, motion(range(6), range(6), tail=True))
        self.assertEqual((burden["prehistory_ticks"], burden["horizon_ticks"]), (70, 157))
        self.assertEqual(burden["nuisance_events"], 1)
        self.assertAlmostEqual(burden["prehistory_speed_deficit_m"], .6)
        self.assertAlmostEqual(burden["speed_deficit_m"], .7)
        self.assertAlmostEqual(burden["prehistory_extra_brake_s"], .15)
        self.assertAlmostEqual(burden["prehistory_steer_delta_s"], .06)
        lateral = matrix._benign_burden(base, motion(steering=range(6)))
        self.assertEqual(lateral["speed_deficit_m"], 0.)
        self.assertAlmostEqual(lateral["prehistory_steer_delta_s"], .06)
        self.assertEqual(matrix._benign_burden(base, motion(range(67, 73)))["nuisance_events"], 1)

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


class PhysXT0Tests(unittest.TestCase):
    def test_stationary_spectator_requires_ground_at_interpolated_spawn(self):
        root = design(1)["corridors"][0]
        api = SimpleNamespace(Location=SimpleNamespace, Rotation=SimpleNamespace, Transform=Mock())
        for delay in (0, 2, 240):
            with self.subTest(delay=delay), patch.object(matrix.time, "sleep") as sleep, \
                    patch.object(matrix, "_Episode") as episode, \
                    patch.object(matrix.fixtures, "verify_corridor_transparent_triggers", return_value=[]):
                world = Mock()
                world.get_actors.return_value = []
                world.get_settings.side_effect = lambda: SimpleNamespace(synchronous_mode=False)
                spec = world.get_spectator.return_value
                spec.get_location.return_value = SimpleNamespace(x=90., y=0.)
                # Ten extension points minus 3.5 s at 13 m/s puts ego at x=49.5.
                world.ground_projection.side_effect = lambda loc, _: (
                    None if loc.x == 49.5 and world.wait_for_tick.call_count < delay else object())
                run = dict(seed=419, prehistory_s=3.5)
                context = matrix._episode(api, Mock(), world, Mock(), root, run)
                if delay == 240:
                    with self.assertRaisesRegex(AssertionError, "largemap corridor ground_projection not ready"):
                        with context:
                            self.fail("spawned before ground became ready")
                    episode.assert_not_called()
                else:
                    with context:
                        episode.return_value.spawn.assert_called_once_with("ego", matrix.fixtures.SEDAN, 4.5)
                spec.set_transform.assert_not_called()
                self.assertEqual([call.args[0].x for call in world.ground_projection.call_args_list[:4]],
                                 [90., 0., 175., 49.5])
                self.assertEqual(world.wait_for_tick.call_count, delay)
                self.assertEqual(sleep.call_count, delay)

    @staticmethod
    def step(tick=0, offset=0.):
        seed = logged_tick("B0")["observation"]
        return make_step(tick * 50_000_000, dict(seed["ego"], lateral_offset_m=offset),
                         seed["visible_front_tracks"], [], [], seed["route_waypoints_local"], seed["front_cues"])

    def test_reference_uses_only_passing_b0_initial_observations(self):
        first = self.step()
        row = dict(root_id="3", regime="N", timing="native", arm="B0", status="PASS",
                   run=dict(decisions=[dict(observation=first), None]))
        rows = [row, dict(row, root_id=4, arm="B5", run=None),
                dict(row, root_id=5, status="FAIL", run=None), dict(row, root_id=6, run=dict(decisions=[]))]
        with TemporaryDirectory() as folder:
            shard = Path(folder) / "reference.jsonl"
            shard.write_text("".join(map(matrix.encode_msg, rows)))
            self.assertEqual(matrix._load_t0_reference(shard), {(3, "N", "native"): matrix.encode_msg(first)})

    @contextmanager
    def episodes(self, folder, *observations):
        """Run isolated policy workers against scripted simulator frames."""
        attempts = []
        manifest = folder / "manifest.json"
        dev.save_manifest_v2(manifest, design(1))
        xmls = [folder / "main.xml", folder / "val.xml"]
        for path, xml in zip(xmls, official_xmls()):
            path.write_text(xml.read())
        cli = ["--manifest-v2", str(manifest), "--official-xmls", *map(str, xmls),
               "--worker-python", sys.executable, "--roots", "0", "--regimes", "N"]

        @contextmanager
        def episode(api, client, world, args, root, run, *, transparent_cache=None):
            steps = observations[len(attempts)]
            e = matrix._BranchEpisode(SimpleNamespace(api=api, world=world, args=args, path=[], sign=1), run)
            attempts.append(e)
            e.frame = 0
            e.ego = SimpleNamespace(get_control=lambda: e.actual)
            e.observe = lambda: (steps[e.frame], {1})
            # End the rollout at the corridor boundary after the scripted frames.
            e.position = lambda _: (150. if e.frame == len(steps) else 0., 0.)

            def advance(controls, targets):
                e.actual = controls[0][1]
                e.frame += 1

            e.tick = advance
            try:
                yield e
            finally:
                if e.worker is not None:
                    e.worker.close()

        def setup(e, root, tight):
            e.policy("contingency", e.run["config"])
            return SimpleNamespace(id=1), SimpleNamespace(id=2)

        api = SimpleNamespace(VehicleControl=SimpleNamespace)
        with patch.object(matrix, "_connect", return_value=(api, None, {})), patch.object(matrix, "_load_town"), \
                patch.object(matrix, "_episode", side_effect=episode), patch.object(matrix, "_setup", side_effect=setup), \
                patch.object(matrix, "_lane_footprint", return_value=(0., True)), redirect_stdout(io.StringIO()):
            yield cli, attempts

    def test_matrix_retries_before_drive_and_writes_only_the_passing_run(self):
        first = self.step()
        with TemporaryDirectory() as temp, self.episodes(Path(temp), [self.step(offset=2. ** -12)], [first]) as data:
            cli, attempts = data
            shard, out = Path(temp) / "reference.jsonl", Path(temp) / "matrix.jsonl"
            shard.write_text(matrix.encode_msg(dict(root_id=0, regime="N", timing="exogenous", status="PASS",
                                                   arm="B0", run=dict(decisions=[dict(observation=first)]))))
            matrix.main(cli + ["--arms", "B5", "--t0-reference-jsonl", str(shard), "--out-jsonl", str(out)])
            row, = matrix.iter_jsonl(out)
            rejected, accepted = attempts
            self.assertIsNot(rejected.run, accepted.run)
            self.assertEqual((rejected.frame, rejected.run["decisions"]), (0, []))
            self.assertEqual((row["status"], row["run"]["physx_t0_retries"]), ("PASS", 1))
            self.assertEqual(row["run"]["decisions"][0]["observation"], first)
            self.assertNotIn("t0_reference_jsonl", row["seal"]["settings"])

    def test_b0_runs_first_and_couples_arms_across_resume_without_telemetry(self):
        first, jitter = [self.step()], [self.step(offset=2. ** -12)]
        with TemporaryDirectory() as temp, self.episodes(Path(temp), first, jitter, first, jitter, first) as data:
            cli, attempts = data
            out = Path(temp) / "matrix.jsonl"
            cli += ["--out-jsonl", str(out)]
            matrix.main(cli + ["--arms", "B5,B0"])
            matrix.main(cli + ["--resume", "--arms", "B1"])
            self.assertEqual([e.frame for e in attempts], [1, 0, 1, 0, 1])
            self.assertEqual([(r["arm"], r["run"]["physx_t0_retries"]) for r in matrix.iter_jsonl(out)],
                             [("B0", 0), ("B5", 1), ("B1", 1)])
            panels, _, _, _ = matrix._load_panels([out])
            for arm in ("B5", "B1"):
                self.assertTrue(panels["0", "N", "exogenous"][arm]["coupling"].coupled_through_divergence)
            conflicting = {(0, "N", "exogenous"): matrix.encode_msg(jitter[0])}
            with self.assertRaisesRegex(ValueError, "conflicting B0 t=0"):
                matrix._completed(out, True, {}, t0_ref=conflicting)

    def test_continuation_retries_only_at_tick_zero_and_verifies_the_prefix(self):
        from hegel_contingency.tree_schema import EMPTY_TREE

        steps = [self.step(tick) for tick in range(3)]
        early = [self.step(offset=2. ** -12)]
        late = [steps[0], self.step(1, offset=2. ** -12)]
        limit = 3
        success, exhaustion = [early, late, steps], [late] * limit
        with TemporaryDirectory() as temp, patch.object(matrix, "MAX_T0_RETRIES", limit), \
                self.episodes(Path(temp), steps, *success, *exhaustion, late) as data:
            cli, attempts = data
            tree, incumbent, request, output = [Path(temp) / name for name in
                                               ("tree.json", "incumbent.jsonl", "request.json", "branches.jsonl")]
            tree.write_text(json.dumps(EMPTY_TREE))
            cli += ["--tree-json", str(tree), "--arms", "HEGEL_TREE"]
            matrix.main(cli + ["--out-jsonl", str(incumbent)])
            row, = matrix.iter_jsonl(incumbent)
            trace = row["run"]["decisions"]
            request.write_text(matrix.encode_msg(dict(root_id=0, regime="N", timing="exogenous", policies=["PASS"],
                                                     anchor_tick=2, anchor_trace_decisions=trace)))
            cli += ["--continuation-request-json", str(request), "--continuation-out-jsonl"]
            matrix.main(cli + [str(output)])
            branch, = matrix.iter_jsonl(output)
            _, initial, mid_prefix, accepted = attempts
            self.assertIsNot(initial.run, mid_prefix.run)
            self.assertIsNot(mid_prefix.run, accepted.run)
            self.assertEqual((initial.frame, initial.run["decisions"]), (0, []))
            self.assertEqual((mid_prefix.frame, len(mid_prefix.run["decisions"])), (1, 1))
            self.assertEqual(branch["physx_t0_retries"], 2)
            self.assertEqual(branch["prefix_digest"], bank.verify_common_prefix(trace, branch["branch_trace"], 2))

            mismatch = "common prefix observation mismatch at tick 1"
            exhausted = Path(temp) / "exhausted.jsonl"
            before = len(attempts)
            with self.assertRaisesRegex(matrix._PhysXT0Mismatch, mismatch):
                matrix.main(cli + [str(exhausted)])
            self.assertEqual([e.run["physx_t0_retries"] for e in attempts[before:]], list(range(limit)))
            self.assertEqual(exhausted.read_bytes(), b"")

            contact = Path(temp) / "contact.jsonl"
            with patch.object(matrix.fixtures.CollisionLog, "snapshot", return_value=[dict(frame=1)]), \
                    self.assertRaisesRegex(ValueError, mismatch + " with recorded contact"):
                matrix.main(cli + [str(contact)])
            self.assertEqual(attempts[-1].run["physx_t0_retries"], 0)
            self.assertEqual(attempts[-1].run["collisions"], [dict(frame=1)])
            self.assertEqual(contact.read_bytes(), b"")

    def test_largemap_probes_ignore_one_outlier_and_never_drive(self):
        first, jitter = self.step(), self.step(offset=2. ** -12)
        root = dict(root_id=0, town="Town12")
        args = SimpleNamespace(prehistory_s=0., tm_port=8000, follower_cohort="irreversible_legacy")
        for samples in ((jitter, first, first), (first, jitter, first), (first, first)):
            probes = [Mock() for _ in samples]
            for e, step in zip(probes, samples):
                e.observe.return_value = (step, set())
            with patch.object(matrix, "_episode", side_effect=[nullcontext(e) for e in probes]), \
                    patch.object(matrix, "_setup") as setup:
                actual = matrix._canonical_largemap_t0(None, None, Mock(), args, root, "N", "exogenous",
                                                      {}, "digest", {"arm": "B0"}, {})
            self.assertEqual(actual, matrix.encode_msg(first))
            self.assertEqual(setup.call_count, len(samples))
            for e in probes:
                e.observe.assert_called_once_with()
                e.drive.assert_not_called()


class TelemetryTests(unittest.TestCase):
    def test_canonical_leaf_identity_including_root_and_unknown_route(self):
        tree, support = "a" * 64, "b" * 64
        manifest = telemetry.build_episode_manifest(
            seal=dict(settings=dict(tree_sha256=tree, leaf_support_sha256=support)))
        self.assertEqual(manifest["support_digest"], support)
        for path, status in (("", "PASS"), ("101", "REQUEST"), ("1", "UNKNOWN")):
            receipt = dict(node_path=path, route_status=status, leaf_uid="stale",
                           snapshot=dict(heavy=1), occluder_sign=-1)
            decision = telemetry.build_decision_sidecar(manifest, decision_ns=0, receipt=receipt)
            expected = hashlib.sha256(("hc-leaf-uid/1:%s:%s" % (tree, path)).encode("utf-8")).hexdigest()
            self.assertEqual(decision["leaf_uid"], None if status == "UNKNOWN" else expected)
            self.assertEqual(decision["snapshot"], receipt["snapshot"])
            self.assertEqual(decision["occluder_sign"], -1)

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
        self.assertEqual(first["command_guard_state"], "ACTIVE")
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
            seal = matrix.policy_seal(arm, config)
            hit = arm == "G6"
            run = dict(seed=419, actors=dict(rear=7), config=config, prior_sha256=None,
                       native_backend=seal["native_backend"],
                       collisions=[raw] if hit else [], decisions=[logged_tick(arm)])
            if arm != "B0":
                run["settings_digest"] = run["decisions"][0]["receipt"]["settings_digest"]
            row = dict(root_id=1, root=dict(root_id=1, family_uid="family-1"), regime="R", arm=arm,
                       mechanism="occ_ped_dart", timing="exogenous", status="PASS", safe=not hit,
                       metrics=dict(completed=not hit, follower_tracking_ok=not hit), run=run, seal=seal)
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
                             "--worker-python", sys.executable,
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
                self.assertTrue(config["clean_projection"])
                self.assertEqual(config.get("action_consistent", False), row["arm"] == "HEGEL_TREE")
                self.assertEqual(config["library_version"], "v2")
                self.assertEqual(config["rear_mode"], "candidate_conditioned")
                self.assertFalse(set(config).intersection({"regime", "timing", "mechanism", "follower_cohort"}))
            self.assertEqual({p.name for p in (root / "telemetry").iterdir()}, set(matrix.SIDECARS))


class MatrixIntegrityTests(unittest.TestCase):
    def test_tree_library_inherits_only_when_cli_option_is_omitted(self):
        from hegel_contingency.tree_schema import EMPTY_TREE

        with TemporaryDirectory() as folder, patch.object(matrix, "_run_matrix") as run:
            tree = Path(folder) / "tree.json"
            cli = ["--out-jsonl", str(Path(folder) / "out.jsonl"), "--tree-json", str(tree)]

            def config(*options):
                matrix.main([*cli, *options])
                return matrix._policy_config(run.call_args.args[0], "HEGEL_TREE")

            tree.write_text(json.dumps(EMPTY_TREE))
            self.assertEqual(config()["library_version"], "v1")
            self.assertEqual(config("--library-version", "v2")["library_version"], "v2")
            tree.write_text(json.dumps(dict(EMPTY_TREE, library_version="v2")))
            self.assertEqual(config()["library_version"], "v2")
            self.assertNotIn("library_version", matrix._policy_config(run.call_args.args[0], "B0"))
            self.assertEqual(config("--library-version", "v2")["library_version"], "v2")
            with self.assertRaisesRegex(ValueError, "conflicts with document tag"):
                config("--library-version", "v1")
            tree.write_text(json.dumps(dict(EMPTY_TREE, library_version="v1")))
            with self.assertRaisesRegex(ValueError, "only v2"):
                config()

    def test_separate_tree_and_comparator_options(self):
        with TemporaryDirectory() as folder:
            support = Path(folder) / "leaf_support.json"
            support.write_text("{}")
            args = SimpleNamespace(prior_model_json=None, library_version="v1", clean_projection=False,
                                   rear_mode="hard_stop_legacy", action_consistent=True, tree_json=None,
                                   leaf_support_json=support, discover_prior_probe=True, partition="discover")
            for arm in matrix.DEFAULT_ARMS.split(",") + list(matrix.V4_ARMS):
                config = matrix._policy_config(args, arm)
                self.assertEqual(config.get("action_consistent", False), arm in ("G6", "HEGEL_TREE"))
                self.assertEqual("leaf_support_path" in config, arm == "HEGEL_TREE")
                self.assertEqual("discover_prior_probe" in config, arm == "HEGEL_TREE")
            config = matrix._policy_config(args, "HEGEL_TREE")
            self.assertEqual(config["leaf_support_path"], str(support.resolve()))
            sealed = matrix.policy_seal("HEGEL_TREE", config)
            self.assertEqual(sealed["settings"]["leaf_support_sha256"], hashlib.sha256(b"{}").hexdigest())
            support.write_text("{ }")
            self.assertNotEqual(matrix.policy_seal("HEGEL_TREE", config), sealed)
        for partition in ("selection", "unopened_confirmation"):
            with self.assertRaisesRegex(ValueError, "discover_prior_probe is forbidden outside discover partition"):
                matrix.main(["--partition", partition, "--discover-prior-probe"])

    @staticmethod
    def _rescue_panel(roots):
        from hegel_contingency.certification import REGIMES
        from hegel_contingency.receipts import EpisodeCouplingOutcome
        from hegel_contingency.seal import PARTS, PolicySeal

        seal = PolicySeal("S", "1" * 40, tuple((p, "a" * 64) for p in PARTS))
        seals = dict.fromkeys(("B0", "B5", "G6"), seal)
        changed = EpisodeCouplingOutcome(True, True, 0, None, "applied_divergence")
        step = logged_tick("B0")["observation"]
        panels = {}
        for i in roots:
            for regime in REGIMES:
                hit = regime == "E"
                base = dict(safe=not hit, rescue_eligible=hit, prefix=step, crossed=True,
                            contacts={"van"} if hit else set())
                trial = dict(safe=True, coupling=changed, contacts=set())
                panels[str(i), regime, "exogenous"] = dict(B0=base, B5=trial, G6=trial)
        return panels, seals

    def test_missing_candidate_keeps_full_rescues_and_blocks_otherwise_approved_panel(self):
        panels, seals = self._rescue_panel(range(100))
        with patch.object(matrix, "_load_panels", return_value=(panels, seals, {}, [])), \
                redirect_stdout(io.StringIO()):
            complete = matrix.aggregate_jsonl("full")
            self.assertTrue(complete["arms"]["G6"]["certification"]["approved"])
            self.assertTrue(complete["conflicts"])
            del panels["0", "E", "exogenous"]["G6"]
            result = matrix.aggregate_jsonl("missing")["arms"]["G6"]["certification"]
        self.assertFalse(result["approved"])
        self.assertFalse(result["panel_complete"])
        self.assertEqual(result["panel_b5_rescues"], 100)
        self.assertEqual(result["regime_reports"]["E"]["b5_rescues"], 100)
        self.assertEqual(result["b5_retention"], .99)
        self.assertIn("panel_incomplete", result["failed_gates"])

    def test_missing_whole_cells_cannot_turn_60_of_120_rescues_into_an_approval(self):
        panels, seals = self._rescue_panel(range(120))
        expected_ids = ["/".join(k) for k in panels]
        with patch.object(matrix, "_load_panels", return_value=(panels, seals, {}, [])), \
                redirect_stdout(io.StringIO()):
            full = matrix.aggregate_jsonl("full")["arms"]["G6"]["certification"]
            self.assertTrue(full["approved"])
            self.assertEqual(full["panel_b5_rescues"], 120)
            for root in range(60):
                del panels[str(root), "E", "exogenous"]
            arm = matrix.aggregate_jsonl("dropped")["arms"]["G6"]
            # Even if all remaining rescues are retained, none of the 60
            # missing B0/B5 baselines can be assumed to have been observed.
            report = arm["certification"]
            self.assertEqual(report["panel_b5_rescues"], 60)
            self.assertFalse(report["panel_complete"])
            self.assertFalse(report["approved"])
            self.assertEqual(report["failed_gates"], ["panel_incomplete"])
            self.assertEqual(len(arm["missing_pairs"]), 60)
            self.assertIn(dict(episode_id="0/E/exogenous", missing=["B0", "B5", "G6"]), arm["missing_pairs"])

            for key in tuple(panels):
                if int(key[0]) < 60:
                    del panels[key]
            arm = matrix.aggregate_jsonl("roots", expected_episode_ids=expected_ids)["arms"]["G6"]
            self.assertEqual(len(arm["missing_pairs"]), 300)
            self.assertFalse(arm["certification"]["approved"])

    def test_aggregate_only_checks_wholly_missing_partition_roots_and_timing(self):
        manifest = design()
        roots = [r["root_id"] for r in matrix._partition_roots(manifest, "selection")]
        panels, seals = self._rescue_panel(roots[:-1])
        panels = {k: v for k, v in panels.items() if k[1] in ("E", "N")}
        with TemporaryDirectory() as temp, redirect_stdout(io.StringIO()), \
                patch.object(matrix, "_load_panels", return_value=(panels, seals, {}, [])):
            path, summary = Path(temp) / "sealed.json", Path(temp) / "summary.json"
            dev.save_manifest_v2(path, manifest)
            matrix.main(["--aggregate-only", "--in-jsonl", "subset.jsonl", "--summary-json", str(summary),
                         "--manifest-v2", str(path), "--partition", "selection", "--regimes", "E,N",
                         "--timing-twins"])
            arm = json.loads(summary.read_text())["arms"]["G6"]
            missing = {m["episode_id"] for m in arm["missing_pairs"]}
            wanted = {"%s/%s/native" % (r, regime) for r in roots for regime in ("E", "N")}
            wanted.update("%s/%s/exogenous" % (roots[-1], regime) for regime in ("E", "N"))
            self.assertEqual(missing, wanted)
            for report in arm["by_timing"].values():
                self.assertFalse(report["panel_complete"])
                self.assertFalse(report["approved"])
                self.assertIn("panel_incomplete", report["failed_gates"])

    def test_aggregate_rejects_wrong_manifest_root(self):
        manifest = design(1)
        root = matrix._partition_roots(manifest, "discover")[0]
        row = dict(root_id=0, root=root, mechanism=root["mechanism"], run=dict(source_manifest_digest="wrong"))
        with patch.object(matrix, "iter_jsonl", return_value=[row]), self.assertRaisesRegex(ValueError, "manifest"):
            matrix.aggregate_jsonl("wrong", expected_manifest=manifest)

    def test_unsupported_leaf_preserves_guard_evidence_and_policy_seal(self):
        from hegel_contingency.seal import PARTS, PolicySeal

        with TemporaryDirectory() as temp:
            tree = Path(temp) / "tree.json"
            action = bank.continuation_action("FULL_ADMISSIBLE")
            tree.write_text(json.dumps(dict(schema="hegel-tree/1", root=dict(leaf=action))))
            config = dict(arm="HEGEL_TREE", tree_json_path=str(tree))
            manifest = matrix.policy_seal("HEGEL_TREE", config)
            worker = matrix._tree_worker()
            ack = worker.handle(dict(cmd="reset", mode="contingency", episode_id="dev", config=config))
            step = logged_tick("B0")["observation"]
            offer = worker.handle(step)
            final = worker.handle(dict(cmd="feedback", applied=offer["u_selected"]))
        tick = dict(receipt=final, observation=step, offered_trace=offer["trace_digest"])
        run = dict(ack, config=config, decisions=[tick])
        parts = tuple((key, hashlib.sha256(matrix.encode_msg(
            dict(part=key, manifest=manifest)).encode()).hexdigest()) for key in PARTS)
        base = PolicySeal("S", manifest["code_commit"], parts)
        replay = matrix._recorded_seal("HEGEL_TREE", run, manifest)
        self.assertEqual(replay, worker.executor.bind_policy_seal(base))
        self.assertNotEqual(replay, base)
        sidecar = telemetry.build_decision_sidecar(telemetry.build_episode_manifest(run=run), tick)
        for record in offer, final, sidecar:
            self.assertEqual((record["guard_state"], record["command_guard_state"], record["mask"]),
                             ("INSUFFICIENT_SUPPORT", "OUT", 0))
            self.assertEqual(record["leaf_uid"], final["leaf_uid"])
        verified, = matrix._trace([tick], "HEGEL_TREE", None, ack["tree_sha256"])
        self.assertEqual(verified.receipt.guard_state, "OUT")
        for field, value in (("guard_state", "OUT"), ("command_guard_state", "ACTIVE"),
                             ("command_guard_state", None), ("leaf_uid", "a" * 64),
                             ("settings_digest", "b" * 64), ("authority_mode", "DISCOVER_PRIOR_PROBE")):
            changed = final.copy()
            if value is None:
                del changed[field]
            else:
                changed[field] = value
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValueError):
                    matrix._trace([dict(tick, receipt=changed)], "HEGEL_TREE")
                changed["decision_state_digest"] = matrix._tree_decision_digest(changed)
                with self.assertRaises(ValueError):
                    matrix._trace([dict(tick, receipt=changed)], "HEGEL_TREE")

    def test_continuation_keeps_incumbent_leaf_and_support(self):
        from hegel_contingency.tree_compile import compile_tree

        skip = dict(leaf=dict(mode="PASS"))
        doc = dict(schema="hegel-tree/1", root=dict(test=dict(feature="heavy", ge=1), no=skip, yes=skip))
        compiled = compile_tree(doc)
        step = logged_tick("B0")["observation"]
        with TemporaryDirectory() as temp:
            tree, support = (Path(temp) / name for name in ("tree.json", "support.json"))
            tree.write_text(json.dumps(doc))
            config = dict(arm="HEGEL_TREE", tree_json_path=str(tree), leaf_support_path=str(support),
                          continuation_policy="FULL_ADMISSIBLE", continuation_anchor=0)
            for center, status in ((1, "REQUEST"), (0, "UNSUPPORTED_LEAF_PASS")):
                leaf = dict(status="ACTIVE_ELIGIBLE", eligible=True, n_towns=2, n_distinct_towns=2,
                            n_families=4, n_independent_roots=4, category=["tree"], dimensions=["heavy"],
                            center=[center], covariance=[[.01]], shrinkage=.2)
                support.write_text(json.dumps(dict(tree_sha256=compiled.tree_sha256, leaves={"1": leaf},
                                                   compiled_bytecode_digest=compiled.compiled_bytecode_digest)))
                worker = matrix._tree_worker()
                worker.handle(dict(cmd="reset", mode="contingency", episode_id="dev", config=config))
                offer = worker.handle(step)
                final = worker.handle(dict(cmd="feedback", applied=offer["u_selected"]))
                self.assertEqual((final["node_path"], final["raw_route_status"], final["route_status"]),
                                 ("1", "REQUEST", status))
                self.assertEqual(final["mask"], final["raw_mask"] if center else 0)
                if not center:
                    self.assertEqual(final["guard_state"], "INSUFFICIENT_SUPPORT")
                tick = dict(receipt=final, observation=step, offered_trace=offer["trace_digest"])
                matrix._trace([tick], "HEGEL_TREE", None, compiled.tree_sha256)
                metrics = dict(completed=True, legal=True, script_executed=True,
                               follower_tracking_ok=True, timeout=False)
                outcome = matrix._continuation_outcome(True, metrics, [], anchor_receipt=final)
                if center:
                    self.assertEqual(outcome["status"], bank.FEASIBLE)
                else:
                    self.assertEqual(outcome, dict(status=bank.UNTESTED, loss=None, acceptable=None))
                    with self.assertRaisesRegex(ValueError, "guard state"):
                        matrix._continuation_outcome(True, metrics, [], anchor_receipt=dict(final, mask=1))
                    with self.assertRaisesRegex(ValueError, "safety"):
                        matrix._continuation_outcome(True, metrics, [{}], anchor_receipt=final)

    def test_isolated_worker_binds_tree_fields_through_feedback(self):
        from hegel_contingency.tree_schema import EMPTY_TREE

        with TemporaryDirectory() as temp:
            tree = Path(temp) / "tree.json"
            tree.write_text(json.dumps(EMPTY_TREE))
            config = dict(arm="HEGEL_TREE", tree_json_path=str(tree))
            with matrix.WorkerProcessClient(sys.executable, SCRIPT) as worker:
                ack = worker.request(dict(cmd="reset", mode="contingency", episode_id="dev", config=config))
                step = logged_tick("B0")["observation"]
                offer = worker.request(step)
                final = worker.request(dict(cmd="feedback", applied=offer["u_selected"]))
        tick = dict(receipt=final, observation=step, offered_trace=offer["trace_digest"])
        self.assertEqual(len(matrix._trace([tick], "HEGEL_TREE", None, ack["tree_sha256"])), 1)
        for key, change in dict(tree_sha256="b" * 64, node_path="0", mask=5, owner_leaf="1",
                                selected_contract_id="dv1/y0/full", snapshot={"heavy": 0}).items():
            edited = deepcopy(tick)
            edited["receipt"][key] = change
            with self.subTest(field=key):
                with self.assertRaisesRegex(ValueError, "decision_state_digest"):
                    matrix._trace([edited], "HEGEL_TREE")
                edited["receipt"]["decision_state_digest"] = matrix._tree_decision_digest(edited["receipt"])
                with self.assertRaisesRegex(ValueError, "worker trace"):
                    matrix._trace([edited], "HEGEL_TREE")


    def test_continuation_cli_replays_actual_controls_and_verifies_every_arm(self):
        from hegel_contingency.tree_schema import EMPTY_TREE
        from hegel_contingency.tree_compile import action_masks

        with TemporaryDirectory() as temp:
            directory = Path(temp)
            tree, manifest, request, output = [directory / name for name in
                                               ("tree.json", "manifest.json", "request.json", "branches.jsonl")]
            tree.write_text(json.dumps(EMPTY_TREE))
            design_data = design(1)
            dev.save_manifest_v2(manifest, design_data)
            xmls = [directory / "main.xml", directory / "val.xml"]
            for path, data in zip(xmls, official_xmls()):
                path.write_text(data.read())
            cli = ["--manifest-v2", str(manifest), "--tree-json", str(tree), "--library-version", "v2",
                   "--discover-prior-probe", "--worker-python", sys.executable,
                   "--official-xmls", *map(str, xmls), "--continuation-request-json", str(request),
                   "--continuation-out-jsonl", str(output)]
            seed = logged_tick("B0")["observation"]
            steps = [make_step(i * 50000000, seed["ego"], seed["visible_front_tracks"], [], [],
                               seed["route_waypoints_local"], seed["front_cues"]) for i in range(2)]
            incumbent = matrix._tree_worker()
            config = dict(matrix.fixtures.F08_CONFIG, arm="HEGEL_TREE", follower_tail=True,
                          tree_json_path=str(tree), library_version="v2", discover_prior_probe=True)
            incumbent.handle(dict(cmd="reset", episode_id="episode", mode="contingency", config=config))
            trace = []
            for step in steps:
                offer = incumbent.handle(step)
                # CARLA reports the automatic gear after applying the selected command.
                final = incumbent.handle(dict(cmd="feedback", applied=dict(offer["u_selected"], gear=1)))
                trace.append(dict(observation=step, receipt=final, offered_trace=offer["trace_digest"]))
            applied = trace[0]["receipt"]["u_applied"]
            self.assertNotEqual(trace[0]["receipt"]["u_selected"], applied)
            anchor = dict(root_id=0, partition="discover", regime="E", timing="exogenous",
                          anchor_tick=1, anchor_trace_decisions=trace)
            for change in (dict(partition="selection"), dict(partition="unopened_confirmation"),
                           dict(regime="T"), dict(policies=["UNKNOWN"]), dict(anchor_tick=2)):
                request.write_text(json.dumps(dict(anchor, **change)))
                with self.assertRaises(ValueError):
                    matrix.main(cli)
            request.write_text(json.dumps(anchor))
            dispatched = []

            def episode(api, client, world, args, root, run):
                e = object.__new__(matrix._BranchEpisode)
                e.run, e.frame = run, 0
                e.api = SimpleNamespace(VehicleControl=SimpleNamespace)
                e.ego = SimpleNamespace(get_control=lambda: e.actual)
                e.worker_python = sys.executable
                e.position = lambda _: (0., 0.)

                def advance(controls, targets):
                    e.actual = controls[0][1]
                    if not e.frame:
                        dispatched.append(vars(e.actual))
                    e.frame += 1

                e.tick = advance
                return nullcontext(e)

            def rollout(e, root, regime, timing, *, expected_t0_obs):
                self.assertEqual(expected_t0_obs, matrix.encode_msg(steps[0]))
                e.run["timeline"] = {}
                e.policy("contingency", e.run["config"])
                for step in steps:
                    e.drive(step)
                return dict(completed=True, legal=True, script_executed=True, follower_tracking_ok=True,
                            timeout=False)

            def client(*_):
                return SimpleNamespace(request=matrix._tree_worker().handle)

            with patch.object(matrix, "_connect", return_value=(None, None, {})), \
                    patch.object(matrix, "_load_town"), patch.object(matrix, "_episode", side_effect=episode), \
                    patch.object(matrix, "_rollout", side_effect=rollout), \
                    patch.object(matrix, "WorkerProcessClient", side_effect=client):
                self.assertEqual(matrix.main(cli), 0)
            rows = list(matrix.iter_jsonl(output))
            self.assertEqual(tuple(row["policy"] for row in rows), bank.CONTINUATION_BANK_V2)
            self.assertEqual(dispatched, [applied] * 7)
            for row in rows:
                branch = row["branch_trace"]
                matrix._trace(branch, "HEGEL_TREE", None, row["tree_sha256"])
                self.assertEqual(row["prefix_digest"], bank.verify_common_prefix(trace, branch, 1))
                self.assertEqual(row["root_id"], design_data["corridors"][0]["family_uid"])
                self.assertIsNone(branch[0]["receipt"]["continuation_policy"])
                after = branch[1]["receipt"]
                self.assertEqual(after["continuation_policy"], row["policy"])
                self.assertEqual(after["authority_mode"], "DISCOVER_PRIOR_PROBE")
                masks = action_masks(bank.continuation_action(row["policy"]), library_version="v2")
                self.assertEqual(after["mask"], masks[after["occluder_sign"] + 1])


class OnlineLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location(
            "online", SCRIPT.with_name("run_v4_online_hegel_loop.py"))
        cls.loop = importlib.util.module_from_spec(spec)
        with patch.object(sys, "path", sys.path.copy()):
            spec.loader.exec_module(cls.loop)

    def test_pass_anchor_waits_for_active_support(self):
        receipt = dict(history_ready=True, bound=True, route_status="PASS", j_base=0., phase="BASE",
                       emergency_active=False, snapshot=dict.fromkeys(self.loop.DIMENSIONS, 0))
        ticks = [dict(receipt=dict(receipt, leaf_support_state=s)) for s in ("OUT", "ACTIVE")]
        self.assertEqual(self.loop._choose_anchor(ticks), 1)
        self.assertIsNone(self.loop._choose_anchor([dict(receipt=receipt)]))

    def test_uncoupled_probe_never_fits_support(self):
        from hegel_contingency.contracts import Command, Observation, Packet
        from hegel_contingency.receipts import CommandReceipt, TickReceipt

        def tick(i, digest="a", brake=0.):
            ns = i * 50_000_000
            obs = Observation(ns, (Packet("speed", ns, ns, digest * 64),))
            u = Command(**control(brake))
            return TickReceipt(obs, CommandReceipt.create(u, u, u, u, "base", "ACTIVE"), "c" * 64)

        loop = self.loop
        key = ("1", "E", "exogenous")
        panel = object.__new__(loop.DiscoverPanel)
        panel.reference = {key: {"B0": dict(trace=[tick(0), tick(1), tick(2)])}}
        trial = dict(trace=[tick(0), tick(1, "b"), tick(2, brake=.5)])
        with patch.object(panel, "run"), patch.object(panel, "_load", return_value={key: {loop.ARM: trial}}), \
                patch.object(loop, "_fit_support") as fit:
            with self.assertRaisesRegex(ValueError, "uncoupled Discover probe"):
                panel.probe("T_0", {}, None)
            fit.assert_not_called()

    def test_verified_noncontact_b0_failure_gets_no_rescue_credit(self):
        from dataclasses import replace
        from hegel_contingency.receipts import EpisodeCouplingOutcome

        loop = self.loop
        manifest = design(1)
        root = matrix._partition_roots(manifest, "discover")[0]
        coupled = EpisodeCouplingOutcome(True, True, 1, None, "applied_divergence")
        reference = {}
        for regime in loop.REGIMES:
            base = dict(safe=regime != "E", family_uid=root["family_uid"], contacts=set(), rescue_eligible=False)
            reference[str(root["root_id"]), regime, "exogenous"] = dict(
                B0=base, B5=dict(safe=True, contacts=set(), coupling=coupled))
        args = SimpleNamespace(library_version="v2", out_dir=None, manifest_v2=None,
                               official_xmls=None, roots="0", b0_b5_shard=SCRIPT)
        with patch.object(dev, "load_manifest_v2", return_value=manifest), \
                patch.object(loop.DiscoverPanel, "_load", return_value=reference):
            panel = loop.DiscoverPanel(args)
        self.assertTrue(all(e.verified for e in panel.b0))
        self.assertFalse(panel.b5)
        entry = panel.gate(panel.b0, [replace(e, safe=True) for e in panel.b0], True)
        self.assertTrue(entry.panel_complete)
        self.assertNotIn("incomplete_panel", entry.failed_gates)
        self.assertFalse(entry.vs_b0.wins)
        self.assertEqual(entry.d_e, 0.)

    def test_support_counts_physical_families_and_requires_distinct_towns(self):
        from hegel_contingency.guard import SupportSample
        from hegel_contingency.tree_schema import EMPTY_TREE
        samples = [SupportSample(str(i), ("tree",), "", (i, 0.)) for i in range(4)]
        towns = {str(i): "Town06" for i in range(4)}

        def leaf():
            return self.loop._fit_support(EMPTY_TREE, samples * 4, towns, "v2")["leaves"][""]

        self.assertEqual(leaf()["status"], "SHADOW_SPARSE")
        towns["0"] = "Town12"
        self.assertEqual(leaf()["status"], "ACTIVE_ELIGIBLE")
        self.assertEqual(leaf()["n_independent_roots"], 4)

    def test_class_b_skips_ancestor_feature_before_ranking(self):
        loop = self.loop
        tree = dict(schema="hegel-tree/1", library_version="v2", root=dict(
            test=dict(feature="overlap_bp", ge=1000), no=dict(leaf=dict(mode="PASS")),
            yes=dict(leaf=dict(mode="PASS"))))
        compiled = loop.compile_tree(tree)
        evidence = []
        for i, feasible in enumerate(("PASS", "FIRM_ZERO_EARLY")):
            name = str(i)
            records = [bank.ContinuationRecord(name, name, 0, "a" * 64, p, bank.FEASIBLE, 0., True)
                       if p == feasible else bank.ContinuationRecord(name, name, 0, "a" * 64, p, bank.INFEASIBLE)
                       for p in bank.CONTINUATION_BANK_V2]
            evidence.append(dict(group_key=(compiled.tree_sha256, "1"), library_version="v2",
                                 partition="discover", regime="E", world_id=name, current_loss=1.,
                                 snapshot=dict(overlap_bp=2000 + 1000 * i, rear_ref_mm=1000 * i),
                                 records=list(map(vars, records))))
        unfiltered = loop._diagnose_group("1", evidence, "v2")
        self.assertEqual(unfiltered.best_split.predicate, "overlap_bp>=3000")
        diagnosis = loop._diagnose_group("1", evidence, "v2", loop._ancestor_features_by_leaf(compiled))
        self.assertEqual(diagnosis.best_split.predicate, "rear_ref_mm>=1000")
        proposer = loop._proposer(SimpleNamespace(rounds=1, proposer_backend="deterministic"))
        candidate = loop._propose(proposer, tree, [diagnosis], evidence, "v2")
        self.assertEqual(candidate["root"]["yes"]["test"], dict(feature="rear_ref_mm", ge=1000))
        self.assertEqual(loop.compile_tree(candidate).leaf_paths, ("0", "10", "11"))

    def test_rejected_deterministic_patch_is_charged_once_per_slot(self):
        from hegel_contingency.tree_schema import EMPTY_TREE

        loop = self.loop
        records = [bank.ContinuationRecord("w", "r", 0, "a" * 64, p, bank.FEASIBLE,
                                           float(p != "PASS"), p == "PASS")
                   for p in bank.CONTINUATION_BANK_V1]
        evidence = [dict(group_key=(loop.tree_digest(EMPTY_TREE), ""), partition="discover",
                         regime="E", library_version="v1", world_id="w", current_loss=1.,
                         records=list(map(vars, records)))]
        witness = loop._diagnose_group("", evidence, "v1")
        self.assertEqual(witness.replacement_policy, "PASS")  # Unchanged leaf, rejected by the compiler.
        proposer = loop._proposer(SimpleNamespace(rounds=2, proposer_backend="deterministic"))
        for _ in range(2):
            self.assertIsNone(loop._propose(proposer, EMPTY_TREE, [witness, witness], evidence, "v1"))
        self.assertEqual([(p["round"], p["attempt"], p["validation_status"]) for p in proposer.provenance],
                         [(1, 1, "REJECTED"), (2, 1, "REJECTED")])
        self.assertTrue(proposer.exhausted)

    def test_split_uses_measured_actions_and_only_authorized_witnesses(self):
        from hegel_contingency.tree_schema import EMPTY_TREE, tree_digest
        from hegel_contingency.tree_revision import diagnose_leaf_residuals

        loop = self.loop
        for version in ("v1", "v2"):
            tree = EMPTY_TREE if version == "v1" else dict(EMPTY_TREE, library_version="v2")
            group = (tree_digest(tree), "")
            action = "FIRM_ZERO_EARLY" if version == "v1" else "PURE_LAT_AWAY_EARLY"
            evidence, worlds = [], []
            for i, feasible in enumerate(("PASS", action)):
                name = "%d/E/exogenous" % i
                rows = [bank.ContinuationRecord(name, str(i), 0, "a" * 64, p, bank.FEASIBLE, 0., True)
                        if p == feasible else bank.ContinuationRecord(name, str(i), 0, "a" * 64, p, bank.INFEASIBLE)
                        for p in bank.continuation_policies(version)]
                snapshot = dict(heavy=i)
                features = dict(group_key=group, library_version=version, regime="E",
                                partition="discover", snapshot=snapshot, current_loss=1.)
                world, = bank.build_conflict_worlds_from_continuations(rows, {name: features}, lambda _: {})
                worlds.append(world.to_revision_world(features=snapshot))
                evidence.append(dict(features, world_id=name, records=[vars(row) for row in rows]))
            diagnosis = diagnose_leaf_residuals("", worlds)
            self.assertEqual(diagnosis.residual_class.value, "CLASS_B_SPLIT")
            proposer = loop._proposer(SimpleNamespace(rounds=1, library_version=version,
                                                       proposer_backend="deterministic"))
            with self.assertRaisesRegex(ValueError, "unbound"):
                loop._propose(proposer, tree, [diagnosis], evidence[:1], version)
            result = loop._propose(proposer, tree, [diagnosis], evidence, version)
            self.assertEqual(proposer.provenance[-1]["patch"]["evidence"], diagnosis.evidence_digest)
            self.assertEqual(result["root"]["no"]["leaf"], {"mode": "PASS"})
            self.assertEqual(result["root"]["yes"]["leaf"], bank.continuation_action(action, version))
            self.assertEqual(result["root"]["test"], dict(feature="heavy", ge=1))
            self.assertTrue(proposer.exhausted)
            self.assertIsNone(loop._propose(proposer, tree, [diagnosis], evidence, version))

    def test_codex_backend_sees_actual_v2_tree_and_rejects_stale_parent(self):
        from hegel_contingency.tree_schema import tree_digest
        from hegel_contingency.tree_revision import diagnose_leaf_residuals

        loop = self.loop
        tree = dict(schema="hegel-tree/1", library_version="v2",
                    root=dict(leaf=bank.continuation_action("PURE_LAT_AWAY_EARLY")))
        group = (tree_digest(tree), "")
        records = [bank.ContinuationRecord("w", "family", 0, "a" * 64, policy, bank.FEASIBLE,
                                           float(policy != "PASS"), policy == "PASS")
                   for policy in bank.CONTINUATION_BANK_V2]
        features = dict(group_key=group, partition="discover", regime="N", current_loss=1., library_version="v2")
        world, = bank.build_conflict_worlds_from_continuations(records, {"w": features}, lambda _: {})
        diagnosis = diagnose_leaf_residuals("", [world.to_revision_world()])
        evidence = [dict(features, world_id="w", records=[vars(r) for r in records])]
        calls = []

        def backend(prompt):
            payload = json.loads(prompt.splitlines()[-1])
            self.assertEqual(payload["tree"], tree)
            self.assertEqual(payload["parent"], tree_digest(tree))
            self.assertNotIn("family", prompt)
            calls.append(payload)
            return json.dumps(dict(schema="tree-patch/1", library_version="v2", op="REPLACE",
                                   parent="0" * 64 if len(calls) == 1 else payload["parent"],
                                   evidence=payload["allowed_evidence"][0], target="", action=dict(mode="PASS")))

        stub = SimpleNamespace(_codex_cli=backend, MODEL="test")
        with patch.dict(sys.modules, run_offline_t0_synthesis=stub):
            proposer = loop._proposer(SimpleNamespace(rounds=1, library_version="v2", proposer_backend="codex_cli"))
            candidate = loop._propose(proposer, tree, [diagnosis], evidence, "v2")
        self.assertEqual(candidate["root"]["leaf"], {"mode": "PASS"})
        self.assertEqual(proposer.total_patches, 2)
        log = proposer.provenance[-1]
        self.assertEqual(log["tree_sha256"], tree_digest(candidate))
        self.assertEqual(log["patch"]["evidence"], diagnosis.evidence_digest)
        self.assertEqual(log["bound_evidence_sha256"], loop.canonical_digest(
            dict(witness=loop._json(diagnosis), evidence=evidence)))

    def test_dry_run_refines_one_discover_failure_and_reuses_admitted_tree(self):
        from hegel_contingency.tree_schema import EMPTY_TREE
        loop = self.loop
        with TemporaryDirectory() as folder:
            tmp = Path(folder)
            out = tmp / "results"
            xmls = [tmp / name for name in ("routes.xml", "val.xml")]
            for path, data in zip(xmls, official_xmls()):
                path.write_text(data.read())
            data = design(4)
            dev.save_manifest_v2(tmp / "manifest.json", data)
            roots = matrix._partition_roots(data, "discover")[::4]
            (tmp / "tree.json").write_text(json.dumps(dict(EMPTY_TREE, library_version="v2")))
            (tmp / "frozen.jsonl").touch()
            args = loop.parse_args([
                "--init-tree-json", str(tmp / "tree.json"), "--arm-name", "empty",
                "--b0-b5-shard", str(tmp / "frozen.jsonl"), "--manifest-v2", str(tmp / "manifest.json"),
                "--official-xmls", *map(str, xmls), "--out-dir", str(out),
                "--roots", "0,4,8,12", "--rounds", "2", "--dry-run-replay"])
            ego = logged_tick("B0")["observation"]["ego"]
            van = dict(gap_m=25., lateral_m=3.5, kind="occluder", speed_mps=0.)

            def trace(config, rescue, visible=True):
                worker = matrix._tree_worker() if config["arm"] == loop.ARM else UnifiedPolicyWorkerServer()
                ack = worker.handle(dict(cmd="reset", config=config, mode="contingency", episode_id="dev"))
                ticks = []
                for i in range(70 + 87):
                    step = make_step(i * 50_000_000, ego, [van] if visible and i == 30 else [], [], [], [[10., 0.]], [])
                    offer = worker.handle(step)
                    applied = control(.5) if i == 30 and rescue else control()
                    if "continuation_policy" in config:
                        applied = dict(offer["u_selected"], gear=1)
                    final = worker.handle(dict(cmd="feedback", applied=applied))
                    ticks.append(dict(observation=step, receipt=final, offered_trace=offer["trace_digest"]))
                return ack, ticks

            metrics = dict(script_executed=True, legal=True, completed=True, timeout=False,
                           follower_tracking_ok=True, ticks=157, horizon_seconds=157 * matrix.fixtures.DT)
            hit = [dict(frame=100, other_actor_id=7)]
            versions = dict(client="0.9.15", server="0.9.15")
            timeline = dict(observation_start_frame=0, rear_response_delay_s=1.3,
                            rear_speed_error_mps=0., rear_prebrake_error_mps=0.,
                            ego_brake_frame=None, rear_brake_frame=None)

            def rows(path):
                stem = path.stem
                candidate = stem.startswith("candidate") or stem == "incumbent_1"
                for arm in (("B0", "B5") if stem == "frozen" else (loop.ARM,)):
                    config = dict(matrix.fixtures.F08_CONFIG, arm=arm, follower_tail=True)
                    if arm == loop.ARM:
                        tree = "candidate_0" if stem.startswith("candidate") else "T_1" if candidate else "T_0"
                        config.update(tree_json_path=str(out / (tree + ".json")), library_version="v2")
                        if stem.endswith("probe"):
                            config.update(discover_prior_probe=True)
                        else:
                            support = "candidate_0_support" if tree == "candidate_0" else "leaf_support_" + tree[-1]
                            config.update(leaf_support_path=str(out / (support + ".json")))
                    if stem == "continuations_0":
                        request, = json.loads((out / "continuations_0_request.json").read_text())["requests"]
                        self.assertEqual(request["anchor_tick"], 30)
                        for policy in request["policies"]:
                            safe = policy == "PURE_LAT_AWAY_EARLY"
                            _, branch = trace(dict(config, continuation_policy=policy, continuation_anchor=30), safe)
                            digest = bank.verify_common_prefix(request["anchor_trace_decisions"], branch, 30)
                            yield dict(world_id=request["world_id"], root_id=roots[0]["family_uid"],
                                       policy=policy, prefix_digest=digest, anchor_tick=30, branch_trace=branch,
                                       scenario_id=0, follower_cohort="irreversible_legacy", versions=versions,
                                       timeline=timeline, actors=dict(van=7),
                                       tree_sha256=request["tree_sha256"], source_manifest_digest=data["sha256"],
                                       partition="discover", regime="E", timing="exogenous", library_version="v2",
                                       safe=safe, metrics=metrics, collisions=[] if safe else hit,
                                       status="FEASIBLE" if safe else "INFEASIBLE",
                                       loss=0. if safe else None, acceptable=True if safe else None)
                        return
                    seal = matrix.policy_seal(arm, config)
                    ack, ticks = trace(config, candidate or arm == "B5")
                    _, benign = trace(config, False, visible=False)
                    for root in roots:
                        for regime in loop.REGIMES:
                            failed = (root == roots[0] and regime == "E" and arm != "B5" and not candidate)
                            run = dict(ack, seed=matrix.fixtures.SEED + root["root_id"], actors=dict(van=7),
                                       config=config, source_manifest_digest=data["sha256"], prehistory_s=3.5,
                                       follower_cohort="irreversible_legacy", timeline=timeline, versions=versions,
                                       collisions=hit if failed else [], decisions=ticks if regime == "E" else benign)
                            yield dict(root_id=root["root_id"], root=root, regime=regime, arm=arm,
                                       mechanism=root["mechanism"], timing="exogenous", safe=not failed,
                                       status="PASS", metrics=metrics, run=run, seal=seal)

            with patch.object(loop.matrix, "iter_jsonl", side_effect=rows):
                result = loop.run_loop(args)
            self.assertEqual(result["rounds"][0]["status"], "ADMITTED_FOR_DEV")
            self.assertEqual(result["rounds"][1]["status"], "NO_ADMISSIBLE_PROPOSAL")
            self.assertEqual(result["b5_rescue_ids"], ["0/E/exogenous"])
            self.assertEqual(result["discover_root_ids"], sorted(r["root_id"] for r in roots))
            _, admitted, digest = screen._admission(out, data)
            self.assertEqual(admitted.status.value, "ADMITTED_FOR_DEV")
            self.assertEqual(digest, json.loads((out / "round_0.json").read_bytes())["policy_digest"])
            self.assertEqual((out / "T_1.json").read_bytes(), (out / "T_2.json").read_bytes())
            self.assertEqual(json.loads((out / "T_1.json").read_bytes())["root"]["leaf"]["dv"], "ZERO")
            self.assertGreater(result["AULC"], result["V_k"][0])
            reference = next(rows(args.b0_b5_shard))
            truncated = dict(reference, run=dict(reference["run"], decisions=reference["run"]["decisions"][:2],
                                                 collisions=[]), metrics=dict(metrics, ticks=2, horizon_seconds=.10),
                             safe=True)
            with patch.object(loop.matrix, "iter_jsonl", return_value=[truncated]):
                with self.assertRaisesRegex(ValueError, "Discover trajectory"):
                    loop.DiscoverPanel(args)
            for override in (dict(regime="T"), dict(partition="selection"),
                             dict(root=dict(roots[0], partition="unopened_confirmation"))):
                with patch.object(loop.matrix, "iter_jsonl", return_value=[dict(reference, **override)]):
                    with self.assertRaisesRegex(ValueError, "outside sealed Discover"):
                        loop.DiscoverPanel(args)

            def harmful_candidate(path):
                for row in rows(path):
                    if path.stem == "candidate_0" and row["root_id"] == 0 and row["regime"] == "E_R":
                        row["safe"] = False
                        row["run"]["collisions"] = hit
                    yield row

            out = args.out_dir = tmp / "veto"
            args.rounds = 1
            with patch.object(loop.matrix, "iter_jsonl", side_effect=harmful_candidate):
                result = loop.run_loop(args)
            self.assertEqual(result["rounds"][0]["status"], "REJECTED")
            for name in ("T", "leaf_support"):
                self.assertEqual((out / (name + "_0.json")).read_bytes(),
                                 (out / (name + "_1.json")).read_bytes())

    def test_largemap_ray_origin_detection_and_global_cast_ray(self):
        from types import SimpleNamespace
        fixtures = matrix.fixtures

        class Loc:
            def __init__(self, x=0., y=0., z=0.):
                self.x, self.y, self.z = float(x), float(y), float(z)

        api = SimpleNamespace(Location=Loc)
        ego_global = Loc(1750.7, 5434.2, 368.3)
        tile_origin = (1000.0, 5000.0)

        class LargeMapWorld:
            def ground_projection(self, loc, _dist):
                return SimpleNamespace(location=Loc(loc.x, loc.y, 368.3))

            def cast_ray(self, a, b):
                # Replicates CARLA 0.9.15 LargeMap CastRay bug: expects local inputs,
                # returns global hit coordinates (+tile_origin).
                gx = a.x + tile_origin[0]
                gy = a.y + tile_origin[1]
                if abs(gx - ego_global.x) < 1.0 and abs(gy - ego_global.y) < 1.0:
                    return [SimpleNamespace(label="Car", location=Loc(gx, gy, ego_global.z + 0.5))]
                return []

        ego = SimpleNamespace(type_id="vehicle.lincoln.mkz_2020", get_location=lambda: ego_global)
        world = LargeMapWorld()
        detected = fixtures.detect_largemap_ray_origin(api, world, ego)
        self.assertEqual(detected, tile_origin)
        detected_pt = fixtures.detect_largemap_ray_origin_at_point(api, world, ego_global)
        self.assertEqual(detected_pt, tile_origin)
        # Global cast_ray with zero offset misses; with detected offset hits exact global coords.
        self.assertEqual(fixtures.cast_ray_global(api, world, ego_global, ego_global, (0., 0.)), [])
        hits = fixtures.cast_ray_global(api, world, ego_global, ego_global, detected)
        self.assertEqual(len(hits), 1)
        self.assertAlmostEqual(hits[0].location.x, ego_global.x)
        self.assertAlmostEqual(hits[0].location.y, ego_global.y)

    def test_finalize_rear_tracking_excludes_post_impact_bounce_only(self):
        tl = dict(follower_cohort="continuous_gap_delayed", rear_response_delay_s=1.3,
                  observation_start_frame=100, ego_brake_frame=150, rear_brake_frame=140,
                  rear_speed_error_mps=4.8, rear_prebrake_error_mps=0.02)
        run = dict(actors=dict(rear=77), timeline=tl,
                   collisions=[dict(frame=160, other_actor_id=77)])
        metrics = dict(completed=False, follower_tracking_ok=False, legal=True,
                       script_executed=True, timeout=False)
        samples = [(120, 0.02, True, 0.02), (159, 0.12, False, 0.4), (160, 4.8, False, 6.0)]
        matrix._finalize_rear_tracking(run, metrics, "E_R", samples)
        self.assertTrue(metrics["follower_tracking_ok"])
        self.assertEqual(run["timeline"]["rear_collision_frame"], 160)
        self.assertAlmostEqual(run["timeline"]["rear_speed_error_mps"], 0.12)
        measured = [s + (s[0] >= 159,) for s in samples]
        matrix._finalize_rear_tracking(run, metrics, "E_R", measured)
        self.assertEqual(tl["rear_brake_frame"], 158)
        self.assertTrue(metrics["follower_tracking_ok"])
        # Pre-impact follower malfunction MUST still fail tracking.
        bad_samples = [(120, 0.02, True, 0.02), (158, 1.25, False, 1.2), (160, 4.8, False, 6.0)]
        matrix._finalize_rear_tracking(run, metrics, "E_R", bad_samples)
        self.assertFalse(metrics["follower_tracking_ok"])


class EngineeringScreenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from dataclasses import replace
        from hegel_contingency.tree_schema import EMPTY_TREE
        from hegel_contingency.tree_promotion import DevEpisodeOutcome, evaluate_dev_promotion

        loop = screen.loop
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.folder = Path(tmp.name)
        cls.data = design()
        cls.manifest = cls.folder / "manifest.json"
        dev.save_manifest_v2(cls.manifest, cls.data)
        cls.xmls = [cls.folder / name for name in ("routes.xml", "val.xml")]
        for path, xml in zip(cls.xmls, official_xmls()):
            path.write_text(xml.read())
        tree = dict(EMPTY_TREE, library_version="v2")
        tree_path = loop._write(cls.folder / "T_1.json", tree)
        support = loop._write(cls.folder / "leaf_support_1.json", loop._fit_support(tree, [], {}, "v2"))
        args = SimpleNamespace(tree_json=tree_path, leaf_support_json=support, library_version="v2",
                               rear_mode="hard_stop_legacy", clean_projection=False, prior_model_json=None)
        versions = dict(client="0.9.15", server="0.9.15")
        cls.runs, cls.seals = {}, {}
        ego = logged_tick("B0")["observation"]["ego"]
        for arm in ("B0", "B5", loop.ARM):
            config = matrix._policy_config(args, arm)
            cls.seals[arm] = matrix.policy_seal(arm, config)
            worker = matrix._tree_worker() if arm == loop.ARM else UnifiedPolicyWorkerServer()
            ack = worker.handle(dict(cmd="reset", config=config, mode="contingency", episode_id="screen"))
            ticks = []
            for i in range(70 + 87):
                step = make_step(i * 50_000_000, ego, [], [], [], [[10., 0.]], [])
                offer = worker.handle(step)
                applied = control(.5 if arm != "B0" and i == 0 else 0.)
                receipt = worker.handle(dict(cmd="feedback", applied=applied))
                ticks.append(dict(frame=100 + i, applied_frame=101 + i, observation=step, receipt=receipt,
                                  offered_trace=offer["trace_digest"]))
            cls.runs[arm] = dict(ack, config=config, actors=dict(van=7), versions=versions,
                                 source_manifest_digest=cls.data["sha256"], prehistory_s=3.5,
                                 follower_cohort="irreversible_legacy", decisions=ticks)

        seal = cls.seals[loop.ARM]
        cls.digest = matrix._recorded_seal(loop.ARM, cls.runs[loop.ARM], seal).digest()
        root = matrix._partition_roots(cls.data, "discover")[0]
        b0 = [DevEpisodeOutcome(f"{root['root_id']}/{r}/exogenous", root["family_uid"], r, r != "E")
              for r in loop.REGIMES]
        candidate = [replace(e, safe=True) for e in b0]
        entry = evaluate_dev_promotion(b0, candidate, b0, b5_rescue_ids={b0[0].episode_id},
                                       support_ok=True, panel_complete=True)
        row = dict(round=0, status=entry.status.value, policy_digest=cls.digest,
                   tree_sha256=loop.tree_digest(tree), candidate_sha256=loop.tree_digest(tree),
                   support_sha256=loop._digest(support), promotion=loop._ledger(entry),
                   parent_coupling={e.episode_id: dict(coupled_through_divergence=True, diverged=True,
                                                       first_divergence_tick=0, coupling_failure_tick=None,
                                                       reason="applied_divergence") for e in b0},
                   b0=b0, noncontact_failures=[], incumbent=b0, candidate=candidate)
        path = loop._write(cls.folder / "round_0.json", row)
        cls.ledger = dict(partition="discover", regimes=loop.REGIMES, timing="exogenous", library_version="v2",
                          code_commit=seal["code_commit"], sources_sha256=loop.canonical_digest(seal["sources"]),
                          follower_cohort="irreversible_legacy", carla_versions=versions,
                          manifest_sha256=cls.data["sha256"], b5_rescue_ids=[b0[0].episode_id],
                          tree_sha256=row["tree_sha256"], leaf_support_sha256=row["support_sha256"],
                          rounds=[dict(round=0, file=path.name, status=row["status"], sha256=loop._digest(path))])
        for arm in ("B0", "B5"):
            comparator = matrix._recorded_seal(arm, cls.runs[arm], cls.seals[arm])
            cls.ledger[arm.lower() + "_seal_digest"] = comparator.digest()
        loop._write(cls.folder / "ledger.json", cls.ledger)

    def rows(self, partition, *, short=False, include_b5=False):
        selection = partition == "selection"
        regimes = screen.loop.REGIMES if selection else screen.REGIMES
        arms = ("B0", screen.ARM) if selection and not include_b5 else ("B0", "B5", screen.ARM)
        for root in matrix._partition_roots(self.data, partition):
            rid = root["root_id"]
            for regime in regimes:
                for arm in arms:
                    # Short controls collide on the first post-prehistory decision.
                    hit = short or (arm == "B0" and regime == "E")
                    delay = matrix.REAR_DELAYS.get(regime)
                    brake = None if arm == "B0" else 100
                    timeline = dict(observation_start_frame=100, rear_response_delay_s=delay, rear_speed_error_mps=0.,
                                    rear_prebrake_error_mps=0., ego_brake_frame=brake,
                                    rear_brake_frame=matrix._legacy_rear_onset(brake, delay, None) if delay else None)
                    run = dict(self.runs[arm], seed=matrix.fixtures.SEED + rid, timeline=timeline,
                               collisions=[dict(frame=171, other_actor_id=7)] if hit else [])
                    if short:
                        run["decisions"] = run["decisions"][:71]
                    count = len(run["decisions"])
                    metrics = dict(script_executed=True, completed=not short, legal=True, timeout=False,
                                   follower_tracking_ok=True, ticks=count, horizon_seconds=count * matrix.fixtures.DT)
                    yield dict(root_id=rid, root=root, mechanism=root["mechanism"], arm=arm, regime=regime,
                               attempt_uid=f"{rid}/{regime}/{arm}",
                               timing="exogenous", status="PASS", safe=not hit, metrics=metrics, run=run,
                               seal=self.seals[arm])

    def test_complete_verified_shards_pass_screen(self):
        argv = ["--discover-dir", str(self.folder), "--manifest-v2", str(self.manifest),
                "--official-xmls", *map(str, self.xmls), "--selection-shard", "selection",
                "--confirmation-shard", "unopened_confirmation"]
        output = io.StringIO()
        with patch.object(screen.matrix, "iter_jsonl", side_effect=lambda p: self.rows(p.name)), \
                redirect_stdout(output):
            self.assertEqual(screen.main(argv), 0)
        self.assertEqual(json.loads(output.getvalue()), dict(status="PASSED_ENGINEERING_SCREEN",
                         policy_digest=self.digest, selection_cells=64, confirmation_cells=240,
                         missing_pairs=0, uncoupled_pairs=0))

    def test_p1_10_screen_requires_both_comparator_seal_digests(self):
        for field in ("b5_seal_digest", "b0_seal_digest"):
            for value in (None, "", "z" * 64, "f" * 63):
                with self.subTest(field=field, value=value), TemporaryDirectory() as directory:
                    ledger = dict(self.ledger)
                    if value is None:
                        del ledger[field]
                    else:
                        ledger[field] = value
                    screen.loop._write(Path(directory) / "ledger.json", ledger)
                    with self.assertRaisesRegex(ValueError, field):
                        screen.evaluate_screen(Path(directory), self.manifest, self.xmls, [], [])

    def test_p1_10_selection_checks_each_present_comparator_against_discover(self):
        rows = list(self.rows("selection", short=True, include_b5=True))
        with patch.object(screen.matrix, "iter_jsonl", return_value=rows):
            panels, _ = screen._partition(["selection"], self.data, "selection", self.ledger, self.digest)
            self.assertEqual(len(panels), 64)
            for arm in ("B0", "B5"):
                altered = dict(self.ledger, **{arm.lower() + "_seal_digest": "0" * 64})
                with self.subTest(arm=arm), self.assertRaisesRegex(ValueError, arm + " PolicySeal"):
                    screen._partition(["selection"], self.data, "selection", altered, self.digest)

    def test_p1_11_screen_rejects_two_tick_completed_e_and_missing_or_wrong_counts(self):
        trial = next(row for row in self.rows("selection")
                     if row["regime"] == "E" and row["arm"] == screen.ARM)
        self.assertTrue(trial["metrics"]["completed"])
        self.assertFalse(trial["run"]["collisions"])
        for count, ticks in ((2, 2), (156, 156), (157, None), (157, 156)):
            metrics = dict(trial["metrics"], ticks=ticks, horizon_seconds=count * matrix.fixtures.DT)
            if ticks is None:
                del metrics["ticks"]
            row = dict(trial, run=dict(trial["run"], decisions=trial["run"]["decisions"][:count]),
                       metrics=metrics)
            with self.subTest(count=count, ticks=ticks), patch.object(screen.matrix, "iter_jsonl", return_value=[row]):
                with self.assertRaisesRegex(ValueError, "selection trajectory"):
                    screen.evaluate_screen(self.folder, self.manifest, self.xmls, ["selection"], [])

    def test_screen_rejects_missing_unbound_and_uncoupled_pairs(self):
        def load(rows, digest):
            with patch.object(screen.matrix, "iter_jsonl", return_value=rows):
                screen._partition(["shard"], self.data, partition, self.ledger, digest)

        for partition in ("selection", "unopened_confirmation"):
            rows = list(self.rows(partition, short=True))
            with self.subTest(partition=partition, case="missing"), self.assertRaisesRegex(ValueError, "incomplete"):
                load(rows[:-1], self.digest)
            with self.subTest(partition=partition, case="seal"), self.assertRaisesRegex(ValueError, "PolicySeal"):
                load(rows, "0" * 64)
            # Replay the changed prefix so the B0 tape is internally valid but uncoupled.
            run = rows[0]["run"]
            worker = UnifiedPolicyWorkerServer()
            worker.handle(dict(cmd="reset", config=run["config"], mode="contingency", episode_id="screen"))
            for i, tick in enumerate(run["decisions"]):
                step = tick["observation"] if i else logged_tick("B0")["observation"]
                offer = worker.handle(step)
                receipt = worker.handle(dict(cmd="feedback", applied=tick["receipt"]["u_applied"]))
                run["decisions"][i] = dict(tick, observation=step, receipt=receipt, offered_trace=offer["trace_digest"])
            with self.subTest(partition=partition, case="prefix"), self.assertRaisesRegex(ValueError, "uncoupled"):
                load(rows, self.digest)

    def test_selection_exposes_losses_and_new_contacts_even_when_both_fail(self):
        for safe, contacts in ((True, set()), (False, {"rear"})):
            base = dict(family_uid="family", safe=safe, rescue_eligible=bool(contacts), contacts=contacts)
            trial = dict(safe=False, contacts=set() if safe else {"van"})
            rows, _, _ = screen._outcomes({("1", "E", "exogenous"): {"B0": base, "HEGEL_TREE": trial}})
            self.assertTrue(rows[0].protected_harm)

    def test_matched_budget_aulc_interpolates_and_preserves_vetoes(self):
        curves = {"short": [(0, 0.), (1, 1.), (2, 1.), (4, 1.)],
                  "long": [(0, 0.), (2, 0.), (6, 1.), (8, 1.)],
                  "exact": [(0, 0.), (4, 1.), (6, 1.), (9, 1.)]}
        report = screen.matched_budget_aulc(curves)
        self.assertEqual((report["K"], report["B_common"]), (3, 4))
        self.assertEqual(report["arms"]["long"], dict(final_budget=8, equal_k_aulc=.5, matched_budget_aulc=.125))
        self.assertEqual(report["arms"]["exact"]["matched_budget_aulc"], .5)
        self.assertEqual(report["arms"]["short"]["matched_budget_aulc"], .875)
        argv = ["--compare-aulc-dirs"]
        for arm, points in curves.items():
            directory = self.folder / arm
            directory.mkdir()
            argv.append(str(directory))
            budgets, scores = zip(*points)
            ledger = dict(self.ledger, arm_name=arm, cumulative_rollouts=budgets, V_k=scores,
                          discover_root_ids=[0], monitor_version="predictive_v1", conditional_recovery=True,
                          b0_b5_sha256="e" * 64, admitted_curve=points)
            ledger.update(admitted_rounds(directory, points))
            screen.loop._write(directory / "ledger.json", ledger)
            full, matched = {"short": (.75, .75), "long": (.25, 0.), "exact": (5. / 9., 0.)}[arm]
            row = report["arms"][arm]
            row.update(AULC=row["equal_k_aulc"], AULC_admitted=full, matched_budget_aulc_admitted=matched)
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(screen.main(argv), 0)
        self.assertEqual(json.loads(output.getvalue()), report)
        curves["long"][-1] = (8, -float("inf"))
        self.assertEqual(screen.matched_budget_aulc(curves)["arms"]["long"]["matched_budget_aulc"],
                         -float("inf"))
        with self.assertRaises(ValueError):
            screen.matched_budget_aulc(dict(curves, short=curves["short"][:-1]))


if __name__ == "__main__":
    unittest.main()
