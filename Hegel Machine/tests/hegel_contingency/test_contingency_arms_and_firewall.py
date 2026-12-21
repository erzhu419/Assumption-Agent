"""Offline Gate 0B checks, including the actual isolated worker and paired CLI."""
import ast
from contextlib import redirect_stdout
from dataclasses import asdict, replace
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hegel_contingency.contingency_arms import (
    ALL_ARMS, UnifiedContingencyExecutor, UnifiedPolicyWorkerServer, observation_to_scene_geometry,
)
from hegel_contingency.contracts import Command
from hegel_contingency.firewall import (
    OfficialFirewall, assert_no_forbidden_eval_path, parse_official_route_xml,
)
from hegel_contingency.ipc_protocol import SCHEMA_VERSION, WorkerProcessClient, encode_msg, make_step
from hegel_contingency.lattice import GRID, build_nested_delay_library, recompute_reveal_time
from hegel_contingency.track_s import DT, TrackSConfig, TrackSObservation, TrackSPlanner
from hegel_contingency.triggers import ARMS, TriggerInputs, evaluate_trigger


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src/hegel_contingency"
RUNNER = ROOT / "scripts/hegel_contingency/run_carla_dev12_matrix.py"
CONFIG = TrackSConfig(ego_brake_mps2=6., ego_delay_s=.3, follower_brake_mps2=5., follower_delay_s=1.3)
XML = """<routes>
<route id="0" town="Town01"><waypoints>
<position x="-500" y="0" z="2"/><position x="500" y="0" z="2"/>
</waypoints><scenarios/></route>
<route id="1" town="Town01_Opt"><waypoint x="500" y="600" z="0"/></route>
<route id="2" town="Town10HD_Opt"><waypoints><position x="0" y="0" z="0"/>
<position x="0" y="0" z="5"/></waypoints></route></routes>"""


def load_runner():
    spec = importlib.util.spec_from_file_location("dev12", RUNNER)
    module = importlib.util.module_from_spec(spec)
    with patch.object(sys, "path", sys.path.copy()):
        spec.loader.exec_module(module)
    return module


def step(i=0, *, gap=25., rear=None, hazard=None, side=(), v=13., a=0., y=0., limit=13.):
    ego = dict(speed_mps=v, accel_mps2=a, yaw_rad=0., lateral_offset_m=y, speed_limit_mps=limit,
               curvature_inv_m=0., red_light_stop_dist_m=None)
    front, cues = [], []
    if gap is not None:
        front.append(dict(kind="occluder", gap_m=gap, lateral_m=3.5-y, speed_mps=0.))
        if gap <= 30.:
            cues.append(dict(kind="occluder", score=1. - .4 * gap / 30.))
    if hazard is not None:
        front.append(dict(kind="pedestrian", gap_m=hazard, lateral_m=0., speed_mps=0.))
    back = [] if rear is None else [dict(kind="vehicle", gap_m=rear, speed_mps=14., lateral_m=0.)]
    return make_step(i * 50_000_000, ego, front, back, list(side), [[10., -y]], cues)


def reset(arm, **options):
    config = dict(arm=arm, **asdict(CONFIG), **options)
    return dict(cmd="reset", episode_id="test", mode="contingency", config=config)


def worker(arm, **options):
    server = UnifiedPolicyWorkerServer()
    server.handle(reset(arm, **options))
    return server


def drive(server, message):
    offer = server.handle(message)
    return server.handle(dict(cmd="feedback", applied=offer["u_selected"]))


def rollout(arm, *, gap=25., rear=None, reveal=None, ticks=80):
    """20 Hz kinematic plant. A revealed pedestrian stops in the ego corridor."""
    server = worker(arm)
    x, y, v, a = 0., 0., 13., 0.
    crossing = gap + 6.5
    rows = []
    for i in range(ticks):
        visible = reveal is not None and i >= reveal
        if visible and crossing <= x:
            break
        obs = step(i, gap=gap-x if gap > x else None, hazard=crossing-x if visible else None,
                   rear=rear+x-14.*i*DT if rear is not None else None, v=v, a=a, y=y)
        row = drive(server, obs)
        rows.append(row)
        u = row["u_applied"]
        a = 3. * u["throttle"] - CONFIG.ego_brake_mps2 * u["brake"]
        next_v = max(0., v + a * DT)
        x += .5 * DT * (v + next_v)
        y += DT * v * u["steer"]
        v = next_v
    return crossing - x, rows


class FirewallTests(unittest.TestCase):
    def test_towns_routes_and_exact_distance(self):
        routes = parse_official_route_xml(io.StringIO(XML))
        self.assertEqual(len(routes["Town01"]), 2)
        with self.assertRaises(TypeError):
            routes["Town01"][0][0] = (3., 3.)
        f = OfficialFirewall([io.StringIO(XML)])
        for name in ("Town01", "Town01_Opt", "/Game/Carla/Maps/TOWN01_OPT"):
            for points in ([(0., 149.999)], [(0., -300.), (0., 300.)], [(500., 600.)]):
                with self.assertRaisesRegex(ValueError, "^FIREWALL_VIOLATION:"):
                    f.assert_dev_segment_allowed(name, points)
        self.assertEqual(f.assert_dev_segment_allowed("Town01_Opt", [(0., 150.), (500., 150.)]),
                         dict(town="Town01_Opt", normalized_town="Town01", min_clearance_m=150.,
                              official_routes_checked=2, passed=True))
        for name in ("Town10HD", "Town10HD_Opt"):
            with self.assertRaisesRegex(ValueError, "^FIREWALL_VIOLATION:"):
                f.assert_dev_segment_allowed(name, [(89., 120.)])
            self.assertTrue(f.assert_dev_segment_allowed(name, [(90., 120.)])["passed"])
        self.assertEqual(f.assert_dev_segment_allowed("Town06", [(0., 0.)])["official_routes_checked"], 0)

    def test_closed_on_invalid_geometry_and_forbidden_inputs(self):
        for xml in ("<routes/>", "<routes>", XML.replace('x="500"', 'x="nan"')):
            with self.assertRaises(ValueError):
                OfficialFirewall([io.StringIO(xml)])
        with self.assertRaises(ValueError):
            OfficialFirewall([])
        f = OfficialFirewall([io.StringIO(XML)])
        for points in ([], [(math.nan, 0.)]):
            with self.assertRaises(ValueError):
                f.assert_dev_segment_allowed("Town01", points)
        for name in ("Bench2Drive220.xml", "bEnch2drive_0.0.4_val.xml", "halos_eval_only/log",
                     "Halos-366/clip", "halos%5feval_only"):
            with self.assertRaisesRegex(ValueError, "FIREWALL_VIOLATION"):
                assert_no_forbidden_eval_path(name)
        assert_no_forbidden_eval_path("dev/episode.jsonl")
        with self.assertRaisesRegex(ValueError, "FIREWALL_VIOLATION"):
            worker("G6", prior_model_path="halos_eval_only/prior.json")


class PolicyTests(unittest.TestCase):
    def test_causal_geometry_and_conservative_follower(self):
        obs = TrackSObservation.from_step(step(rear=18., y=.15, a=.2))
        scene = observation_to_scene_geometry(obs, CONFIG, follower_tail=True)
        self.assertEqual((scene.ego.v0, scene.ego.y0, scene.ego.a0), (13., .15, .2))
        self.assertEqual(scene.obstacle.s_lo, scene.occluder.s_hi + 1.)
        self.assertLess(scene.obstacle.v_y, 0.)
        self.assertGreater(recompute_reveal_time(scene), 0.)
        self.assertEqual(scene.rear.realizations, ((5., 1.3), (5., 1.6)))
        self.assertIsNone(observation_to_scene_geometry(TrackSObservation.from_step(step(gap=46.))))
        obs = TrackSObservation.from_step(step(hazard=15.))
        self.assertIsNone(observation_to_scene_geometry(obs).occluder)
        for kind in ("pedestrian", "cyclist", "cut_in", "lead"):
            track = dict(kind=kind, gap_m=8., lateral_m=1.2, speed_mps=3., v_y=-1.)
            direct = observation_to_scene_geometry(replace(obs, visible_front_tracks=(track,)))
            self.assertEqual(direct.obstacle.v_y, -1.)
            self.assertEqual(direct.obstacle.s_lo, direct.ego.length / 2. + 8.)
        prev = replace(obs, visible_front_tracks=(dict(track, lateral_m=1.3),))
        current = replace(prev, decision_ns=50_000_000, visible_front_tracks=(
            dict(gap_m=8., lateral_m=1.2, speed_mps=3., kind="lead"),))
        self.assertAlmostEqual(observation_to_scene_geometry(current, previous=prev).obstacle.v_y, -2.)

    def test_all_arms_and_exact_signal_library(self):
        self.assertEqual(len(set(ALL_ARMS)), 19)
        obs = TrackSObservation.from_step(step())
        library = build_nested_delay_library(observation_to_scene_geometry(obs, CONFIG))
        self.assertEqual(len(library.evaluations), 97)
        for arm in ALL_ARMS:
            with self.subTest(arm=arm):
                server = worker(arm)
                row = drive(server, step())
                self.assertEqual(row["arm"], arm)
                self.assertGreaterEqual(row["plan_ms"], 0.)
                self.assertEqual(row["u_selected"], row["u_applied"])
                if arm in ARMS:
                    inputs = TriggerInputs(25./13., row["front_prior_score"], library, True)
                    decision = evaluate_trigger(arm, inputs)
                    self.assertEqual(row["trigger_activate"], decision.activate)
                    self.assertAlmostEqual(row["vop_d"], decision.vop_d)
                    self.assertAlmostEqual(row["vop_b0"], decision.vop_b0)
                    if decision.activate:
                        self.assertIn(row["selected_contract_id"], {q.contract_id for q in GRID[1:]})
                drive(server, step(1, gap=None))

    def test_bypass_matches_track_s_including_actual_memory(self):
        base = TrackSPlanner(CONFIG)
        base.reset("test")
        server = worker("B0")
        for i in range(20):
            message = step(i, v=10.+i/10., y=.1, rear=18., hazard=6. if i > 12 else None)
            expected = base.propose(TrackSObservation.from_step(message))
            offer = server.handle(message)
            for key in ("u_base", "u_proposed", "u_selected"):
                self.assertEqual(encode_msg(asdict(expected)), encode_msg(offer[key]))
            actual = replace(expected, steer=-.125) if i % 3 == 0 else expected
            base.apply_feedback(actual)
            final = server.handle(dict(cmd="feedback", applied=asdict(actual)))
            self.assertEqual(final["controller_memory_digest"], base.controller_memory_digest)
            self.assertEqual(final["guard_state"], "BYPASSED")

    def test_benign_redundant_losses_and_phantom_braking(self):
        trials = {a: rollout(a, gap=45., ticks=10)[1] for a in ("B0", "B2", "G2", "G6")}
        self.assertTrue(all(r["vop_d"] == 0. for r in trials["G6"]))
        self.assertGreater(trials["G2"][0]["raw_shrinkage"], .1)
        for a in ("G2", "B2"):
            self.assertTrue(all(r["u_applied"]["brake"] > 0. for r in trials[a]))
        for base, selective in zip(trials["B0"], trials["G6"]):
            self.assertEqual(selective["u_applied"], base["u_applied"])
            self.assertEqual(selective["controller_memory_digest"], base["controller_memory_digest"])

    def test_stopping_tail_ablation_and_recheck(self):
        for arm in ("B1", "B4a", "B1+", "B2", "B3", "B4b", "B4c", "B5", "G6"):
            rows = rollout(arm, rear=18., ticks=10)[1]
            self.assertAlmostEqual(rows[0]["rear_min_gap_m"], -1.816666666666667)
            for row in rows:
                self.assertFalse(row["rear_feasible"])
                if arm in ("B1", "B4a"):
                    self.assertGreater(row["u_applied"]["brake"], 0.)
                else:
                    self.assertEqual(row["u_applied"], row["u_base"])
                    self.assertEqual(row["arbitration_reason"], "rear_gap_reject")
        server = worker("G6")
        clear = drive(server, step())
        tight = drive(server, step(1, rear=18.))
        self.assertEqual(clear["front_prior_score"], tight["front_prior_score"])
        self.assertGreater(tight["u_proposed"]["brake"], 0.)
        self.assertEqual(tight["phase"], "PHYSICAL_FALLBACK")
        self.assertEqual(tight["u_applied"], tight["u_base"])

    def test_urgent_preparation_and_forward_parity(self):
        reveal = 29
        failure, _ = rollout("B0", reveal=reveal)
        clearance, rows = rollout("G6", reveal=reveal)
        other, forward = rollout("Bforward", reveal=reveal)
        self.assertLess(failure, 0.)
        self.assertGreater(clearance, 1.)
        self.assertGreater(rows[0]["vop_d"], .05)
        self.assertTrue(all(r["u_applied"]["brake"] > 0 for r in rows[:reveal]))
        self.assertLess(rows[0]["u_applied"]["brake"], .01)
        self.assertEqual(len({r["selected_contract_id"] for r in rows[:reveal]}), 1)
        self.assertIn("RECOVERING", [r["phase"] for r in rows])
        self.assertEqual(rows[-1]["phase"], "BASE")
        self.assertEqual(other, clearance)
        for a, b in zip(rows, forward, strict=True):
            self.assertEqual(a["u_applied"], b["u_applied"])
            self.assertEqual(a["selected_contract_id"], b["selected_contract_id"])
            self.assertEqual(b["parity_checked"], 97)
            self.assertEqual(b["false_safe"] + b["false_unsafe"] + b["parity_unresolved"], [])

    def test_side_blockage_and_recovery_preemption(self):
        side = [dict(kind="vehicle", gap_m=1., speed_mps=13., lateral_m=-2.5)]
        server = worker("G6")
        first = drive(server, step())
        self.assertLess(first["u_applied"]["steer"], 0.)
        blocked = drive(server, step(1, side=side))
        self.assertEqual(blocked["arbitration_reason"], "side_blocked")
        self.assertEqual(blocked["u_applied"], blocked["u_base"])
        # A blocked side at planning time admits only a straight or opposite shift.
        row = drive(worker("B5"), step(side=side))
        self.assertNotIn("y-0.4", row["selected_contract_id"])
        server = worker("G6")
        drive(server, step())
        ramp = drive(server, step(1, gap=None))
        self.assertEqual(ramp["phase"], "RECOVERING")
        self.assertAlmostEqual(ramp["u_applied"]["steer"], first["u_applied"]["steer"] * .75)
        self.assertEqual(drive(server, step(2, gap=None, side=side))["phase"], "PHYSICAL_FALLBACK")

    def test_guard_thresholds_and_external_front_prior(self):
        narrow = dict(guard_config=dict(enter=.01, exit=.05))
        self.assertFalse(drive(worker("G6", **narrow), step())["trigger_activate"])
        self.assertTrue(drive(worker("B4c", **narrow), step())["trigger_activate"])
        self.assertFalse(drive(worker("G6", thresholds={"gamma_d": 1.}), step())["trigger_activate"])
        wrapped = UnifiedContingencyExecutor("G6", CONFIG)
        rebuilt = worker("G6", guard_config=asdict(wrapped.guard))
        self.assertEqual(wrapped.guard, rebuilt.executor.guard)
        model = dict(feature_names=["gap_m"], weights=[-1.], bias=0., mean=[15.], scale=[1.])
        with patch.object(Path, "read_text", return_value=json.dumps(model)):
            external = drive(worker("G6", prior_model_path="b3_residual_model.json"), step())
            self.assertLess(external["front_prior_score"], .001)
            self.assertFalse(external["trigger_activate"])
        for arm in ("B3", "Bsim", "Bretrieval"):
            with patch.object(Path, "read_text", side_effect=AssertionError("unexpected model access")):
                result = drive(worker(arm, prior_model_path="unused.json"), step(rear=18.))
                self.assertEqual(result["front_prior_score"], drive(worker(arm), step())["front_prior_score"])

    def test_isolated_stdio_validation_feedback_and_reset(self):
        with WorkerProcessClient(sys.executable, SRC / "contingency_arms.py") as client:
            self.assertEqual(client.request(reset("G6"))["schema"], SCHEMA_VERSION)
            with self.assertRaises(ValueError):
                client.request(dict(step(), mechanism="forbidden"))
            offer = client.request(step())
            with self.assertRaisesRegex(RuntimeError, "missing applied feedback"):
                client.request(step(1))
            applied = asdict(Command(0., .075, .75))
            final = client.request(dict(cmd="feedback", applied=applied))
            self.assertEqual(final["u_applied"], applied)
            self.assertNotEqual(final["trace_digest"], offer["trace_digest"])
            for key in ("arm", "trigger_activate", "vop_b0", "vop_d", "selected_contract_id",
                        "guard_state", "plan_ms"):
                self.assertEqual(final[key], offer[key])
            client.request(reset("G6"))
            self.assertEqual(client.request(step())["trace_digest"], offer["trace_digest"])
            client.request(reset("B0"))
            self.assertEqual(client.request(step())["guard_state"], "BYPASSED")
            self.assertTrue(client.request(dict(cmd="shutdown"))["ok"])
        self.assertEqual(client.process.returncode, 0)


class MatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = load_runner()

    def test_evaluator_python38_and_inherited_integrity(self):
        for path in (RUNNER, SRC / "firewall.py"):
            tree = ast.parse(path.read_text(), feature_version=(3, 8))
            self.assertFalse(any(isinstance(node, (ast.BitOr, ast.Match)) for node in ast.walk(tree)))
        for method in ("sight", "observe", "drive", "close"):
            self.assertIs(getattr(self.runner._Episode, method), getattr(self.runner.fixtures.Episode, method))
        self.assertEqual(self.runner.parse_roots("0-2,5,8:11"), [0, 1, 2, 5, 8, 9, 10])
        with self.assertRaises(ValueError):
            self.runner.parse_roots("0-5,5")
        with self.assertRaises(ValueError):
            self.runner.parse_roots("12")

    def test_paved_firewalled_disjoint_discovery(self):
        # Each map offers an officially blocked road plus two well-separated roads.
        def lane(y, road):
            path = []
            for i in range(26):
                rot = SimpleNamespace(yaw=0., pitch=0., roll=0.)
                tf = SimpleNamespace(location=SimpleNamespace(x=5.*i, y=y, z=0.), rotation=rot)
                adj = SimpleNamespace(lane_type="Driving", lane_width=3.5,
                                      transform=SimpleNamespace(location=SimpleNamespace(x=5.*i, y=y+3.5)))
                wp = SimpleNamespace(transform=tf, lane_width=3.5, road_id=road, s=5.*i, lane_id=-1,
                                     is_junction=False, get_left_lane=lambda: None,
                                     get_right_lane=lambda a=adj: a, next=lambda d, j=i: [path[j+1]])
                path.append(wp)
            return path[0]

        starts = [lane(y, i) for i, y in enumerate((0., 300., 450.))]
        world = SimpleNamespace(get_map=lambda: SimpleNamespace(generate_waypoints=lambda _: starts))
        with patch.object(self.runner, "_load_town", return_value=world):
            roots = self.runner.discover_firewalled_dev12_roots(None, [io.StringIO(XML)])
        self.assertEqual(len(roots), 12)
        self.assertEqual(len({(r["town"], r["route"][0]) for r in roots}), 12)
        for m in self.runner.MECHANISMS:
            self.assertEqual(sum(r["mechanism"] == m for r in roots), 3)
        for r in roots:
            self.assertEqual(r["sign"], 1)
            self.assertTrue(r["firewall"]["passed"])
            if r["town"] in ("Town01_Opt", "Town10HD_Opt"):
                self.assertGreaterEqual(r["route"][0][1], 150.)

    def test_timing_twins_measured_stopping_tail_and_van_proof(self):
        runner = self.runner
        root = dict(mechanism="occ_ped_dart")
        van, actor = SimpleNamespace(id=2), SimpleNamespace(id=3)
        for regime, delay in (("E_R", 26), ("T", 29)):
            for timing in ("exogenous", "native"):
                loc = SimpleNamespace(x=0., y=0., distance=lambda point: 0.)
                ego = SimpleNamespace(get_location=lambda: loc,
                                      bounding_box=SimpleNamespace(extent=SimpleNamespace(y=.9)))
                follower = SimpleNamespace(id=4, speed=14.)
                path = [SimpleNamespace(lane_width=3.5, transform=SimpleNamespace(
                    location=loc, rotation=SimpleNamespace(yaw=0.)))]
                rays = [dict(actor_id=3, frame=0, hits=[dict(van_hit=True)])]
                e = SimpleNamespace(actors={"rear": follower}, run=dict(origin_m=0., rays=rays),
                                    ego=ego, sign=1, frame=0, path=path, gap=lambda _: 18.,
                                    position=lambda a: (e.frame * DT * 10., 0.),
                                    observe=lambda: (step(e.frame, rear=18.), {2, 4}))

                def advance(message, target_velocities):
                    follower.speed = target_velocities[-1][1]
                    e.frame += 1
                    return dict(u_applied=dict(brake=.2 if e.frame == 10 else 0.))

                e.drive = advance
                with patch.object(runner, "_setup", return_value=(van, actor)), \
                        patch.object(runner, "_hazard", return_value=[]), \
                        patch.object(runner.fixtures, "speed", side_effect=lambda a: a.speed):
                    result = runner._rollout(e, root, regime, timing)
                timeline = e.run["timeline"]
                self.assertTrue(result["completed"])
                self.assertEqual(timeline["launch_frame"], 23 if timing == "exogenous" else 30)
                self.assertEqual(timeline["rear_brake_frame"] - timeline["ego_brake_frame"], delay)
                self.assertEqual(timeline["rear_stop_frame"], 9 + delay + 56)

    def panel(self):
        root = dict(root_id=0, town="Town02_Opt", mechanism="occ_ped_dart")
        rows = []
        for arm in ("G6", "Bforward", "B5", "B0"):
            config = reset(arm)["config"]
            seal = self.runner.policy_seal(arm, config)
            for regime in ("E", "N", "R", "E_R", "T"):
                message = step(rear=18. if regime in ("R", "E_R", "T") else None)
                server = worker(arm)
                offer = server.handle(message)
                receipt = server.handle(dict(cmd="feedback", applied=offer["u_selected"]))
                collision = arm == "B0" and regime == "E"
                run = dict(config=config, seed=419, actors=dict(ego=1, pedestrian=2),
                           collisions=[dict(other_actor_id=2)] if collision else [],
                           decisions=[dict(observation=message, offered_trace=offer["trace_digest"],
                                           receipt=receipt)])
                rows.append(dict(root_id=0, root=root, mechanism=root["mechanism"], status="PASS",
                                 safe=not collision, arm=arm, regime=regime, timing="exogenous",
                                 seal=seal, run=run))
        return rows

    def test_aggregate_only_and_exact_certification(self):
        lines = "".join(encode_msg(r) for r in self.panel())
        with patch.object(Path, "open", return_value=io.StringIO(lines)), \
                patch.object(Path, "write_text") as write, redirect_stdout(io.StringIO()) as table:
            self.assertEqual(self.runner.main(["--aggregate-only", "--in-jsonl", "dev.jsonl",
                                               "--summary-json", "summary.json"]), 0)
        self.assertIn("Retained/B5", table.getvalue())
        summary = json.loads(write.call_args.args[0])
        self.assertEqual(summary["parity"]["parity_checked"], 5 * 97)
        self.assertEqual(summary["parity"]["false_safe"], 0)
        report = summary["arms"]["G6"]
        self.assertEqual(len(report["pairs"]), 5)
        pair = next(p for p in report["pairs"] if p["regime"] == "E")
        self.assertTrue(pair["b5_rescued"])
        self.assertEqual(pair["coupling"]["first_divergence_tick"], 0)
        verdict = report["certification"]
        self.assertEqual(verdict["b5_retention"], 1.)
        self.assertFalse(verdict["approved"])
        self.assertEqual(verdict["exposure_bound"]["n_total"], 1)
        self.assertAlmostEqual(verdict["exposure_bound"]["term_confidence"], 1. - .05 / 3.)
        group, = summary["conflicts"]
        self.assertTrue(group["splits"])
        self.assertIn("G6", group["conflict"]["joint_intersection"])
        self.assertEqual(len(group["worlds"]), 4)

    def test_resume_and_unmatched_coupling(self):
        rows = self.panel()
        retry = dict(rows[0], status="FAIL")
        with patch.object(Path, "exists", return_value=True), \
                patch.object(Path, "stat", return_value=SimpleNamespace(st_size=10)), \
                patch.object(self.runner, "iter_jsonl", return_value=[retry, rows[1]]):
            done, _ = self.runner._completed(Path("dev.jsonl"), True, {"G6": rows[1]["seal"]})
        self.assertEqual(done, {(0, "N", "exogenous", "G6")})
        rows[0]["run"]["decisions"][0]["observation"] = step(gap=26.)
        rows = [r for r in rows if (r["arm"], r["regime"]) != ("B5", "T")]
        with patch.object(self.runner, "iter_jsonl", return_value=rows), redirect_stdout(io.StringIO()):
            arm = self.runner.aggregate_jsonl("dev.jsonl")["arms"]["G6"]
        self.assertEqual(arm["missing_pairs"], [{"episode_id": "0/T/exogenous", "missing": ["B5"]}])
        self.assertEqual(arm["certification"]["b5_retention"], 0.)
        self.assertEqual(arm["certification"]["exposure_bound"]["n_coupling_failures"], 1)
        self.assertIn("b5_retention", arm["certification"]["failed_gates"])

    def test_gate0a_b3_residual_schema_bridge_to_g6(self):
        from tempfile import TemporaryDirectory
        import numpy as np
        from hegel_contingency.locus_features import B3ResidualModel, B3RuleSpec, temporal_features
        from hegel_contingency.contingency_arms import UnifiedPolicyWorkerServer

        dim = len(temporal_features(np.zeros((16, 6, 24))))
        model = B3ResidualModel(B3RuleSpec(), "temporal_residual", 1.0, 0.2,
                                np.zeros(dim, dtype=float), 1.0, "dev")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "b3_residual_model.json"
            path.write_text(model.to_json(), encoding="utf-8")
            server = UnifiedPolicyWorkerServer()
            reply = server.handle(dict(cmd="reset", episode_id="bridge-1", mode="contingency",
                                       config=dict(arm="G6", prior_model_path=str(path))))
            self.assertTrue(reply["ok"])
            for i in range(4):
                msg = step(i, gap=24. - i * .5)
                out = server.handle(msg)
                self.assertTrue(out["ok"])
                self.assertTrue(0. <= out["front_prior_score"] <= 1.)
                server.handle(dict(cmd="feedback", applied=out["u_selected"]))


if __name__ == "__main__":
    unittest.main()
