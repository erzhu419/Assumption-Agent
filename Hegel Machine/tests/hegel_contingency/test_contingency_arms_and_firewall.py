"""Offline Gate 0B checks, including the actual isolated worker and paired CLI."""
import ast
from contextlib import nullcontext, redirect_stdout
from dataclasses import asdict, replace
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from hegel_contingency.contingency_arms import (
    ALL_ARMS, UnifiedContingencyExecutor, UnifiedPolicyWorkerServer, _imminent_visible_threat,
    observation_to_scene_geometry,
)
from hegel_contingency.contracts import Command
from hegel_contingency.firewall import (
    OfficialFirewall, assert_no_forbidden_eval_path, parse_official_route_xml,
)
from hegel_contingency.ipc_protocol import SCHEMA_VERSION, WorkerProcessClient, encode_msg, make_step
from hegel_contingency.lattice import GRID, Feasibility, build_nested_delay_library, recompute_reveal_time
from hegel_contingency.locus_features import (
    B3ResidualModel, B3RuleSpec, temporal_features, track_s_history_to_frames,
)
from hegel_contingency.receipts import canonical_digest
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


def step(i=0, *, gap=25., rear=None, hazard=None, hazard_y=0., hazard_speed=0.,
         side=(), v=13., a=0., y=0., limit=13., van_y=3.5):
    ego = dict(speed_mps=v, accel_mps2=a, yaw_rad=0., lateral_offset_m=y, speed_limit_mps=limit,
               curvature_inv_m=0., red_light_stop_dist_m=None)
    front, cues = [], []
    if gap is not None:
        front.append(dict(kind="occluder", gap_m=gap, lateral_m=van_y-y, speed_mps=0.))
        if gap <= 30.:
            cues.append(dict(kind="occluder", score=1. - .4 * gap / 30.))
    if hazard is not None:
        front.append(dict(kind="pedestrian", gap_m=hazard, lateral_m=hazard_y, speed_mps=hazard_speed))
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
    return logged_step(server, message)["receipt"]


def logged_step(server, message):
    offer = server.handle(message)
    final = server.handle(dict(cmd="feedback", applied=offer["u_selected"]))
    return dict(observation=message, offered_trace=offer["trace_digest"], receipt=final)


def temporal_model(weight=0.):
    weights = np.zeros_like(temporal_features(np.zeros((16, 6, 24))))
    weights[33] = weight
    return B3ResidualModel(B3RuleSpec(), "temporal_residual", 1., 0., weights, 1., "dev")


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
        with self.assertRaisesRegex(ValueError, "zero official routes"):
            f.assert_dev_segment_allowed("Town06", [(0., 0.)])

    def test_b1_unlisted_town_and_halos_blocklist(self):
        xml = '<routes><route town="Town02"><waypoint x="1" y="2"/></route></routes>'
        f = OfficialFirewall([io.StringIO(xml)])
        with self.assertRaisesRegex(ValueError, "FIREWALL_VIOLATION: town Town01 has zero official routes "
                                    "in firewall XMLs; refuse blind approval"):
            f.assert_dev_segment_allowed("Town01", [(0., 0.)])
        opt_in = OfficialFirewall([io.StringIO(xml)], allow_unlisted_towns=True)
        self.assertEqual(opt_in.assert_dev_segment_allowed("Town01", [(0., 0.)])["official_routes_checked"], 0)
        with TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ("bench2drive220.xml", "bench2drive_0.0.4_val.xml")]
            for path in paths:
                path.write_text(xml)
            checked = OfficialFirewall(paths).assert_dev_segment_allowed("Town02", [(500., 0.)])
            self.assertEqual(checked["official_routes_checked"], 2)
            for i, name in enumerate(("halos_eval_only", "Halos-366", "halos%5feval_only")):
                path = Path(tmp) / name / "routes.xml"
                path.parent.mkdir()
                path.write_text(xml)
                link = Path(tmp) / ("alias%d" % i)
                link.symlink_to(path)
                with path.open() as stream:
                    for source in (path, stream, link):
                        with self.assertRaisesRegex(ValueError, "FIREWALL_VIOLATION"):
                            OfficialFirewall([source])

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
            self.assertEqual(selective["controller_memory_digest"], canonical_digest(dict(
                planner=base["controller_memory_digest"],
                front_history_digest=selective["front_history_digest"])))

    def test_b2_rear_lateral_factorial_and_shared_g6_trigger(self):
        for arm in ("B4a", "B4b", "B4c", "G6"):
            with self.subTest(arm=arm):
                expected = "dv3/y0/full" if arm in ("B4a", "B4b") else "dv3/y-0.4/full"
                clear = drive(worker(arm), step())
                self.assertEqual(clear["selected_contract_id"], expected)
                self.assertGreater(clear["vop_d"], .05)
                for threshold in ("gamma_d", "gamma_b"):
                    blocked = drive(worker(arm, thresholds={threshold: 1.}), step())
                    self.assertFalse(blocked["trigger_activate"])
                tight = drive(worker(arm), step(rear=18.))
                if arm in ("B4b", "G6"):
                    self.assertEqual(tight["arbitration_reason"], "rear_gap_reject")
                    self.assertEqual(tight["u_applied"], tight["u_base"])
                else:
                    self.assertEqual(tight["arbitration_reason"], "preventive_braking")
                    self.assertEqual(tight["selected_contract_id"], expected)
                    self.assertEqual(tight["u_applied"], clear["u_applied"])

    def test_b3_exact_10hz_window_warmup_and_missing_slots(self):
        with patch.object(Path, "read_bytes", return_value=temporal_model().to_json().encode()):
            server = worker("G6", prior_model_path="temporal.json")
        with patch("hegel_contingency.contingency_arms.track_s_history_to_frames",
                   wraps=track_s_history_to_frames) as frames:
            for i in range(31):
                row = drive(server, step(2*i, gap=None, hazard=35. - i * .5))
            warmup = frames.call_args_list[0].args[0]
            self.assertEqual(warmup[:15], [dict(visible_front_tracks=[], front_cues=[])] * 15)
            self.assertEqual(warmup[-1]["visible_front_tracks"][0]["gap_m"], 35.)
            self.assertEqual([s["visible_front_tracks"][0]["gap_m"] for s in frames.call_args.args[0]],
                             [35. - i * .5 for i in range(15, 31)])
            self.assertAlmostEqual(row["front_prior_score"], .15515020192002119)
            self.assertEqual(server.executor._front_history[0][0], 1_000_000_000)
            drive(server, step(67, gap=None, hazard=10.))
            # At 3.35 s the 3.0 s observation covers 3.05, but not 3.15 or 3.25.
            gaps = [s["visible_front_tracks"] for s in frames.call_args.args[0][-4:]]
            self.assertEqual((gaps[0][0]["gap_m"], gaps[1], gaps[2], gaps[3][0]["gap_m"]),
                             (20., [], [], 10.))
            drive(server, step(71, gap=None, hazard=8.))
            held = frames.call_args.args[0][-2]
            self.assertEqual(held["visible_front_tracks"][0]["gap_m"], 10.)  # exactly 100 ms old

    def test_b4_hidden_front_history_changes_memory_and_trace_before_action(self):
        rows = []
        with patch.object(Path, "read_bytes", return_value=temporal_model(80.).to_json().encode()):
            for pulse in (46., None):
                server = worker("G6", prior_model_path="temporal.json")
                for i in range(32):
                    row = drive(server, step(i, gap=pulse if i == 2 else None))
                rows.append((row, drive(server, step(32))))
        (a, a_next), (b, b_next) = rows
        for key in ("observation_digest", "front_prior_score", "u_applied"):
            self.assertEqual(a[key], b[key])
        for key in ("front_history_digest", "trace_digest", "controller_memory_digest"):
            self.assertNotEqual(a[key], b[key])
        self.assertAlmostEqual(a_next["front_prior_score"], .9998015946554121)
        self.assertAlmostEqual(b_next["front_prior_score"], .18618382790150853)
        self.assertNotEqual(a_next["u_applied"], b_next["u_applied"])

    def test_stopping_tail_ablation_and_recheck(self):
        for arm in ("B1", "B4a", "B1+", "B2", "B3", "B4b", "B4c", "B5", "G6"):
            rows = rollout(arm, rear=18., ticks=10)[1]
            self.assertAlmostEqual(rows[0]["rear_min_gap_m"], -1.816666666666667)
            for row in rows:
                self.assertFalse(row["rear_feasible"])
                if arm in ("B1", "B4a", "B4c"):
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

    def _tree_preparing_left(self, y=0.):
        leaf = dict(mode="PREP", dv="ANY", lat="ANY", duration="ANY", gate="STANDARD")
        tree = dict(schema="hegel-tree/1", library_version="v2", root=dict(leaf=leaf))
        with patch.object(Path, "read_bytes", return_value=json.dumps(tree).encode()):
            server = worker("HEGEL_TREE", library_version="v2", tree_json_path="tree.json",
                            discover_prior_probe=True)
        for tick in range(31):
            row = drive(server, step(tick, y=y))
        self.assertEqual((row["phase"], row["selected_contract_id"]), ("PREPARING", "dv3/y-0.4/full"))
        self.assertLess(row["u_selected"]["steer"], 0.)
        return server

    def test_tree_vetoes_new_solid_during_preparation_and_commit(self):
        for tick, y, actor in ((31, 0., None), (32, .1, 17.)):
            with self.subTest(tick=tick):
                server = self._tree_preparing_left(y)
                if tick == 32:
                    self.assertEqual(drive(server, step(31, y=y))["phase"], "COMMITTED")
                row = drive(server, step(tick, y=y, van_y=y-2.1, gap=9., hazard=actor, hazard_y=1.2))
                owned = server.executor._immediate["dv3/y-0.4/full"]
                self.assertEqual(owned.status, Feasibility.PHYSICALLY_INFEASIBLE)
                self.assertLess(owned.front_margin, 0.)
                self.assertEqual(row["phase"], "PHYSICAL_FALLBACK")
                self.assertIsNone(row["selected_contract_id"])
                self.assertEqual(row["u_applied"]["steer"], 0.)
                if actor is None:
                    self.assertEqual(row["arbitration_reason"], "physical_veto")
                else:
                    # Even the base plan steers into the van. Keep the emergency brake.
                    self.assertLess(row["u_base"]["steer"], 0.)
                    self.assertEqual(row["u_applied"]["brake"], 1.)

    def test_tree_rechecks_the_remaining_lateral_suffix(self):
        # One second into the shift, the owned quintic sweeps the near van.
        # Restarting from zero would reach it only after passing its far face.
        for van_y, expected in ((-2.11, "PHYSICAL_FALLBACK"), (-3.5, "COMMITTED")):
            with self.subTest(van_y=van_y):
                server = self._tree_preparing_left()
                self.assertEqual(drive(server, step(31))["phase"], "COMMITTED")
                row = drive(server, step(50, v=14., gap=.5, van_y=van_y, hazard=17., hazard_y=1.2))
                restarted = server.executor._immediate["dv3/y-0.4/full"]
                self.assertEqual(restarted.status, Feasibility.FEASIBLE)
                self.assertEqual(row["phase"], expected)
                self.assertEqual(row["u_applied"]["steer"] == 0., expected == "PHYSICAL_FALLBACK")

    def test_tree_does_not_repeat_an_almost_completed_shift(self):
        server = self._tree_preparing_left()
        self.assertEqual(drive(server, step(31))["phase"], "COMMITTED")
        # At 2 s the owned profile has only 23 mm left. A new 400 mm shift
        # from the measured position would hit the van on the left.
        y = -.376832
        row = drive(server, step(70, gap=9., y=y, van_y=y-2.1))
        self.assertLess(server.executor._immediate["dv3/y-0.4/full"].front_margin, 0.)
        self.assertEqual(row["phase"], "COMMITTED")
        self.assertGreaterEqual(row["u_applied"]["steer"], 0.)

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

    def test_parked_van_does_not_veto_lane_keeping(self):
        base = Command(0., .0005, 0.)
        van = [dict(kind="occluder", gap_m=0., speed_mps=0., lateral_m=3.5)]
        start = TrackSObservation.from_step(step())
        alongside = TrackSObservation.from_step(step(1, side=van))
        for arm, shift in (("B4b", 0.), ("B5", -.4), ("B5", .4)):
            with self.subTest(arm=arm, shift=shift):
                executor = UnifiedContingencyExecutor(arm, CONFIG)
                # Mirror the initial occlusion to select a right shift before the side fills.
                front = dict(start.visible_front_tracks[0], lateral_m=-3.5 if shift > 0. else 3.5)
                first = executor.evaluate(replace(start, visible_front_tracks=(front,)), base)
                executor.advance(first.u_selected)
                self.assertEqual(executor.preparation.contract.lateral, shift)
                row = executor.evaluate(alongside, base)
                self.assertGreater(row.u_proposed.steer, 0.)
                if shift > 0.:
                    self.assertEqual(row.arbitration_reason, "side_blocked")
                    self.assertEqual(row.u_selected, base)
                else:
                    self.assertEqual(row.arbitration_reason, "preventive_braking")
                    self.assertEqual(row.u_selected, row.u_proposed)
                    executor.advance(row.u_selected)
                    clear = TrackSObservation.from_step(step(2, gap=None, side=van))
                    ramp = executor.evaluate(clear, Command(0., 0., 0.))
                    self.assertEqual(ramp.arbitration_reason, "recovery_handoff")

    def test_visible_crossing_emergency_brake(self):
        crossing = dict(gap=9., hazard=15.5, hazard_y=2.4, hazard_speed=2.4)
        inactive = drive(worker("G6", thresholds={"gamma_d": 1.}), step(**crossing))
        self.assertEqual(inactive["u_applied"], inactive["u_base"])
        for arm in ("G6", "B5", "B0", "B2"):
            for rear in (None, 18.):
                with self.subTest(arm=arm, rear=rear):
                    server = worker(arm)
                    for i, gap in ((0, 25.), (32, 9.5)):
                        benign = drive(server, step(i, gap=gap))
                        self.assertLess(benign["u_applied"]["brake"], 1.)
                    # On first sight hc-ipc/1 gives scalar speed. The pedestrian is
                    # moving inward at 2.4 m/s, outside Track S's 2 m lateral gate.
                    row = drive(server, step(33, rear=rear, **crossing))
                    self.assertEqual(row["u_base"]["brake"], 0.)
                    if arm in ("B0", "B2"):
                        self.assertLess(row["u_applied"]["brake"], 1.)
                    elif rear is not None:
                        self.assertEqual(row["arbitration_reason"], "rear_gap_reject")
                        self.assertEqual(row["u_applied"], row["u_base"])
                    else:
                        self.assertEqual(row["u_applied"]["brake"], 1.)
                        self.assertEqual(row["u_applied"]["throttle"], 0.)
                        self.assertLess(row["u_applied"]["steer"], 0.)

    def test_visible_threat_corridor_and_crossing_bounds(self):
        obs = TrackSObservation.from_step(step(gap=5.))
        self.assertFalse(_imminent_visible_threat(obs, None))
        previous = TrackSObservation.from_step(step(hazard=16., hazard_y=2.28, hazard_speed=2.4))
        outward = TrackSObservation.from_step(step(1, hazard=15.5, hazard_y=2.4, hazard_speed=2.4))
        self.assertFalse(_imminent_visible_threat(outward, previous))
        parked = dict(kind="vehicle", gap_m=6., lateral_m=3., speed_mps=0.)
        for gap, y, vy, imminent in ((28., 1.8, 0., True), (28.1, 0., 0., False),
                                     (15.5, 2.4, -2.4, True), (15.5, -2.4, 2.4, True),
                                     (15.5, 2.4, 2.4, False), (15.5, 2.4, -.2, False),
                                     (15.5, 3.6, -3., False)):
            with self.subTest(gap=gap, y=y, vy=vy):
                actor = dict(kind="pedestrian", gap_m=gap, lateral_m=y, speed_mps=abs(vy), v_y=vy)
                scene = replace(obs, visible_front_tracks=obs.visible_front_tracks + (parked, actor))
                self.assertEqual(_imminent_visible_threat(scene, None), imminent)

    def test_guard_thresholds_and_external_front_prior(self):
        narrow = dict(guard_config=dict(enter=.01, exit=.05))
        self.assertFalse(drive(worker("G6", **narrow), step())["trigger_activate"])
        self.assertTrue(drive(worker("B4c", **narrow), step())["trigger_activate"])
        self.assertFalse(drive(worker("G6", thresholds={"gamma_d": 1.}), step())["trigger_activate"])
        wrapped = UnifiedContingencyExecutor("G6", CONFIG)
        rebuilt = worker("G6", guard_config=asdict(wrapped.guard))
        self.assertEqual(wrapped.guard, rebuilt.executor.guard)
        model = dict(feature_names=["gap_m"], weights=[-1.], bias=0., mean=[15.], scale=[1.])
        with patch.object(Path, "read_bytes", return_value=json.dumps(model).encode()):
            external = drive(worker("G6", prior_model_path="b3_residual_model.json"), step())
            self.assertLess(external["front_prior_score"], .001)
            self.assertFalse(external["trigger_activate"])
        for arm in ("B3", "Bsim", "Bretrieval"):
            with patch.object(Path, "read_bytes", side_effect=AssertionError("unexpected model access")):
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
        for path in (RUNNER, Path(self.runner.fixtures.__file__), SRC / "firewall.py"):
            tree = ast.parse(path.read_text(), feature_version=(3, 8))
            self.assertFalse(any(isinstance(node, (ast.BitOr, ast.Match)) for node in ast.walk(tree)))
        for method in ("sight", "observe", "drive", "close"):
            self.assertIs(getattr(self.runner._Episode, method), getattr(self.runner.fixtures.Episode, method))
        self.assertEqual(self.runner.parse_roots("0-2,5,8:11"), [0, 1, 2, 5, 8, 9, 10])
        with self.assertRaises(ValueError):
            self.runner.parse_roots("0-5,5")
        with self.assertRaises(ValueError):
            self.runner.parse_roots("12")

    def test_dev12_speed_limit_floor_at_launch(self):
        fixtures, dev = self.runner.fixtures, self.runner._Episode
        self.assertIs(dev.observe, fixtures.Episode.observe)
        self.assertEqual(dev.min_speed_limit_mps, fixtures.F08_EGO_SPEED)
        self.assertEqual(fixtures.Episode.min_speed_limit_mps, 0.)
        start = self.road_map().generate_waypoints(5.)[0]
        start.transform.location.distance = lambda point: point.x
        start.transform.get_forward_vector = lambda: SimpleNamespace(x=1., y=0.)
        ego = Mock()
        ego.get_transform.return_value = start.transform
        ego.get_velocity.return_value = SimpleNamespace(x=fixtures.F08_EGO_SPEED, y=0., z=0.)
        ego.get_acceleration.return_value = SimpleNamespace(x=0., y=0.)
        ego.is_at_traffic_light.return_value = False
        harness = Mock(path=start.next(5.))
        for cls, kmh, expected in ((fixtures.Episode, 30., 30. / 3.6), (dev, 30., fixtures.F08_EGO_SPEED),
                                   (dev, 0., 50. / 3.6), (dev, 60., 60. / 3.6)):
            with self.subTest(cls=cls, kmh=kmh):
                episode = cls(harness, dict(name="launch"))
                episode.ego = ego
                episode.origin_frame = episode.frame = 0
                ego.get_speed_limit.return_value = kmh
                message, _ = episode.observe()
                self.assertEqual(message["ego"]["speed_limit_mps"], expected)
                if cls is dev:
                    self.assertEqual(drive(worker("B0"), message)["u_applied"]["brake"], 0.)

    def test_b1_cli_blocks_evaluation_paths_before_collection(self):
        for option, path in (("--official-xmls", "halos_eval_only/routes.xml"),
                             ("--prior-model-json", "Halos-366/prior.json"),
                             ("--roots-cache", "bench2drive220/cache.json"),
                             ("--xodr-root", "halos_eval_only/maps"),
                             ("--summary-json", "bench2drive_0.0.4_val.xml"),
                             ("--out-jsonl", "Halos-366/out.jsonl")):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, "FIREWALL_VIOLATION"):
                self.runner.main(["--out-jsonl", "dev.jsonl", option, path])

    @staticmethod
    def road_map():
        # Each map offers an officially blocked road plus six well-separated roads.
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

        starts = [lane(y, i) for i, y in enumerate((0., 300., 450., 600., 750., 900., 1050.))]
        return SimpleNamespace(generate_waypoints=lambda _: starts)

    def test_paved_firewalled_disjoint_discovery(self):
        self.assertEqual(self.runner.TOWNS, ("Town06", "Town11", "Town12", "Town13", "Town15"))
        world = SimpleNamespace(get_map=self.road_map)
        with patch.object(self.runner, "_load_town", return_value=world):
            for alias in ("Town01_Opt", "Town1"):
                with self.assertRaisesRegex(ValueError, "distinct CARLA town"):
                    self.runner.discover_firewalled_dev12_roots(None, [io.StringIO(XML)], ("Town01", alias))
            roots = self.runner.discover_firewalled_dev12_roots(
                None, [io.StringIO(XML)], ("Town01_Opt", "Town10HD_Opt"))
        self.assertEqual(len(roots), 12)
        self.assertEqual(len({(r["town"], r["route"][0]) for r in roots}), 12)
        for m in self.runner.MECHANISMS:
            self.assertEqual(sum(r["mechanism"] == m for r in roots), 3)
        for r in roots:
            self.assertEqual(r["sign"], 1)
            self.assertTrue(r["firewall"]["passed"])
            self.assertGreaterEqual(r["route"][0][1], 150.)
            self.assertGreater(r["firewall"]["official_routes_checked"], 0)

    def test_xodr_cpu_roots_cache_round_trip_and_firewall_recheck(self):
        api = SimpleNamespace(Map=Mock(return_value=self.road_map()))
        towns = ("Town01", "Town10HD")
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, carla=api), \
                patch.object(self.runner, "_load_town", side_effect=AssertionError("GPU discovery")):
            base = Path(tmp)
            xml = base / "bench2drive220.xml"
            xml.write_text(XML)
            maps = base / "Maps" / "OpenDrive"
            maps.mkdir(parents=True)
            for town in towns:
                (maps / (town + ".xodr")).write_text("<OpenDRIVE/>")
            cache = base / "cache" / "roots.json"
            args = ["--official-xmls", str(xml), "--towns", ",".join(towns), "--roots-cache", str(cache)]
            self.assertEqual(self.runner.main(args + ["--xodr-root", str(maps.parent)]), 0)
            self.assertEqual([c.args for c in api.Map.call_args_list], [(t, "<OpenDRIVE/>") for t in towns])
            data = json.loads(cache.read_text())
            self.assertEqual(len(data["roots"]), 12)
            self.assertEqual(list(cache.parent.iterdir()), [cache])
            roots = self.runner.discover_firewalled_dev12_roots(None, [xml], towns, roots_cache=cache)
            self.assertEqual(json.loads(json.dumps(roots)), data["roots"])
            self.assertEqual(api.Map.call_count, 2)
            duplicate = roots[:-1] + [dict(roots[1], root_id=11, mechanism=roots[-1]["mechanism"])]
            self.runner._save_roots(cache, towns, duplicate)
            with self.assertRaisesRegex(ValueError, "overlapping cached"):
                self.runner.main(args)
            cache.write_text(json.dumps(data))
            # Block only the final root's near edge (centreline still 153 m away).
            x, y, _ = roots[-1]["route"][0]
            xml.write_text(XML.replace('x="0" y="0"', 'x="%s" y="%s"' % (x, y + 153.)))
            with self.assertRaisesRegex(ValueError, "FIREWALL_VIOLATION"):
                self.runner.main(args)
            data["roots"][0]["sign"] *= -1
            cache.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "cache seal"):
                self.runner.main(args)

    def test_town_polling_and_single_load_per_shard_town(self):
        def world(town):
            return SimpleNamespace(get_settings=lambda: SimpleNamespace(synchronous_mode=False),
                                   get_actors=lambda: [],
                                   get_map=lambda: SimpleNamespace(name="/Maps/" + town))

        stale, ready = world("Town01"), world("Town06")
        client = Mock()
        client.get_world.side_effect = [stale, stale, ready]
        client.load_world.return_value = stale
        with patch.object(self.runner.time, "sleep") as sleep:
            self.assertIs(self.runner._load_town(client, "Town06"), ready)
            self.assertEqual([c.args for c in sleep.call_args_list], [(.25,), (.25,)])
        client.load_world.assert_called_once_with("Town06")
        client.get_client_version.return_value = client.get_server_version.return_value = "0.9.15"
        api = SimpleNamespace(Client=lambda *_: client)
        roots = [dict(root_id=i, town=t, mechanism="occ_ped_dart")
                 for i, t in enumerate(("Town06", "Town12") * 2)]
        cache_sizes = []

        def episode(api, client, current, args, root, run, *, transparent_cache):
            self.assertEqual(current, root["town"])
            cache_sizes.append(len(transparent_cache))
            transparent_cache[current, root["root_id"]] = "[]"
            e = SimpleNamespace(worker_python=sys.executable, run=run, frame=0, ego=None,
                                position=lambda _: (0., 0.))
            worker_client = SimpleNamespace(request=UnifiedPolicyWorkerServer().handle)
            with patch.object(self.runner, "WorkerProcessClient", return_value=worker_client):
                self.runner._Episode.policy(e, "contingency", run["config"])
            return nullcontext(e)

        metrics = dict(completed=True, legal=True, script_executed=True, timeout=False,
                       follower_tracking_ok=True)
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, carla=api), \
                patch.object(self.runner, "discover_firewalled_dev12_roots", return_value=roots), \
                patch.object(self.runner, "_load_town", side_effect=lambda c, t, fresh: t) as load, \
                patch.object(self.runner, "_episode", side_effect=episode), \
                patch.object(self.runner, "_rollout", return_value=metrics), redirect_stdout(io.StringIO()):
            out = Path(tmp) / "dev.jsonl"
            path = Path(tmp) / "prior.json"
            path.write_text(temporal_model().to_json())
            self.runner.main(["--out-jsonl", str(out), "--roots", "0-3", "--arms", "B0,G6",
                              "--regimes", "N", "--prior-model-json", str(path), "--worker-python", sys.executable])
            self.assertEqual([c.args[1] for c in load.call_args_list], ["Town06", "Town12"])
            self.assertEqual(cache_sizes, [0, 1, 1, 2] * 2)
            rows = list(self.runner.iter_jsonl(out))
            self.assertEqual([r["root_id"] for r in rows], [0, 0, 2, 2, 1, 1, 3, 3])
            self.assertIsNone(rows[0]["run"]["prior_sha256"])
            self.assertEqual(rows[1]["run"]["prior_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_transparent_trigger_proof_per_town_and_root(self):
        api, client, world, args = Mock(), Mock(), Mock(), Mock()
        world.get_settings.side_effect = lambda: SimpleNamespace(synchronous_mode=False)
        world.get_actors.return_value = []
        proof = [dict(point=[1., 2., 3.], camera_dist_m=4., rendered_depth_m=10.)]

        def collect(town, root_id, cache=None):
            root = dict(town=town, root_id=root_id, sign=1, route=[(0., 0., 0.)],
                        rotations=[(0., 0., 0.)], lane_widths=[3.5])
            run = dict(name="test", seed=419)
            with self.runner._episode(api, client, world, args, root, run, transparent_cache=cache) as e:
                self.assertEqual(e.transparent_triggers, run["verified_transparent_triggers"])
            return run["verified_transparent_triggers"]

        with patch.object(self.runner._Episode, "spawn"), \
                patch.object(self.runner.fixtures, "verify_corridor_transparent_triggers",
                             side_effect=[proof, [], [], [], []]) as verify:
            cache = {}
            first = collect("Town06", 0, cache)
            first[0]["point"][0] = -1.
            second = collect("Town06", 0, cache)
            self.assertEqual(second, [dict(point=[1., 2., 3.], camera_dist_m=4., rendered_depth_m=10.)])
            verify.assert_called_once()
            for _ in range(2):
                self.assertEqual(collect("Town06", 1, cache), [])
                self.assertEqual(collect("Town12", 0, cache), [])
            self.assertEqual(verify.call_count, 3)
            for _ in range(2):
                collect("Town06", 0)
            self.assertEqual(verify.call_count, 5)

    def scripted_rollout(self, regime, timing="exogenous", *, actual_delay=None, early_drop=0.,
                         lateral=0., yaw=0.):
        runner = self.runner
        root = dict(mechanism="occ_ped_dart")
        van, actor = SimpleNamespace(id=2), SimpleNamespace(id=3)
        loc = SimpleNamespace(x=0., y=lateral, distance=lambda point: abs(lateral))
        tf = SimpleNamespace(location=loc, rotation=SimpleNamespace(yaw=yaw))
        centre = SimpleNamespace(x=0., y=0.)
        box = SimpleNamespace(extent=SimpleNamespace(x=2.3, y=.9), location=centre,
                              rotation=SimpleNamespace(yaw=0.))
        ego = SimpleNamespace(get_transform=lambda: tf, bounding_box=box)
        follower = SimpleNamespace(id=4, speed=14.)
        path = [SimpleNamespace(lane_width=3.5, transform=SimpleNamespace(
            location=centre, rotation=SimpleNamespace(yaw=0.)))]
        rays = [dict(actor_id=3, frame=0, hits=[dict(van_hit=True)])]
        e = SimpleNamespace(actors={"rear": follower}, run=dict(origin_m=0., rays=rays),
                            ego=ego, sign=1, frame=0, path=path, gap=lambda _: 18.,
                            position=lambda a: (e.frame * DT * 10., 0.),
                            observe=lambda: (step(e.frame, rear=18.), {2, 4}))

        def advance(message, target_velocities):
            e.frame += 1
            follower.speed = target_velocities[-1][1]
            if actual_delay is not None:
                follower.speed = max(0., 14. - 5. * max(0., (e.frame - 9) * DT - actual_delay))
            if e.frame == 18:
                follower.speed -= early_drop
            return dict(u_applied=dict(brake=.2 if e.frame == 10 else 0.))

        e.drive = advance
        with patch.object(runner, "_setup", return_value=(van, actor)), \
                patch.object(runner, "_hazard", return_value=[]), \
                patch.object(runner.fixtures, "speed", side_effect=lambda a: a.speed):
            result = runner._rollout(e, root, regime, timing)
        return result, e.run["timeline"]

    def test_timing_twins_measured_stopping_tail_and_van_proof(self):
        for regime, delay in (("E_R", 26), ("T", 29)):
            for timing in ("exogenous", "native"):
                result, timeline = self.scripted_rollout(regime, timing)
                self.assertTrue(result["follower_tracking_ok"])
                self.assertTrue(result["completed"])
                self.assertEqual(timeline["launch_frame"], 23 if timing == "exogenous" else 30)
                self.assertEqual(timeline["rear_brake_frame"] - timeline["ego_brake_frame"], delay)
                self.assertEqual(timeline["rear_stop_frame"], 9 + delay + 56)

    def test_b7_follower_speed_and_premature_measured_onset(self):
        result, timeline = self.scripted_rollout("E_R", actual_delay=.4)
        self.assertAlmostEqual(timeline["rear_speed_error_mps"], 4.5)
        self.assertEqual(timeline["rear_brake_frame"] - timeline["ego_brake_frame"], 8)
        self.assertFalse(result["completed"])
        self.assertFalse(result["follower_tracking_ok"])
        # Below both speed bounds, but the first measured drop is too early.
        for regime in ("R", "E_R", "T"):
            result, early = self.scripted_rollout(regime, early_drop=.15)
            self.assertAlmostEqual(early["rear_speed_error_mps"], .15)
            self.assertFalse(result["follower_tracking_ok"])
            self.assertFalse(result["completed"])
        valid, on_time = self.scripted_rollout("E_R")
        self.assertTrue(self.runner._follower_tracking_ok("E_R", dict(on_time, rear_speed_error_mps=.5)))
        row = next(r for r in self.panel() if r["regime"] == "E_R")
        for bad in (timeline, dict(on_time, rear_speed_error_mps=.501), dict(on_time, rear_brake_frame=17)):
            row["run"]["timeline"] = bad
            row["metrics"] = valid
            with patch.object(self.runner, "iter_jsonl", return_value=[row]), \
                    self.assertRaisesRegex(ValueError, "safety adjudication"):
                self.runner.aggregate_jsonl("dev.jsonl")

    def test_b8_yaw_rotated_corner_crosses_lane_boundary(self):
        for sign in (-1., 1.):
            straight, _ = self.scripted_rollout("R", lateral=sign * .7)
            rotated, _ = self.scripted_rollout("R", lateral=sign * .7, yaw=sign * 20.)
            self.assertTrue(straight["legal"])
            self.assertFalse(rotated["legal"])

    def panel(self):
        root = dict(root_id=0, town="Town02_Opt", mechanism="occ_ped_dart")
        rows = []
        for arm in ("G6", "Bforward", "B5", "B0"):
            config = reset(arm)["config"]
            seal = self.runner.policy_seal(arm, config)
            for regime in ("E", "N", "R", "E_R"):
                message = step(rear=18. if regime in ("R", "E_R", "T") else None)
                server = worker(arm)
                collision = arm == "B0" and regime == "E"
                timeline = dict(rear_response_delay_s=self.runner.REAR_DELAYS.get(regime),
                                ego_brake_frame=None, rear_brake_frame=None,
                                rear_speed_error_mps=0., rear_prebrake_error_mps=0.)
                run = dict(config=config, seed=419, actors=dict(ego=1, pedestrian=2), prior_sha256=None,
                           native_backend=seal["native_backend"],
                           settings_digest=server.executor.settings_digest,
                           collisions=[dict(other_actor_id=2)] if collision else [],
                           timeline=timeline, decisions=[logged_step(server, message)])
                rows.append(dict(root_id=0, root=root, mechanism=root["mechanism"], status="PASS",
                                 safe=not collision, arm=arm, regime=regime, timing="exogenous",
                                 seal=seal, run=run, metrics=dict(follower_tracking_ok=True)))
        return rows

    def test_aggregate_only_and_exact_certification(self):
        lines = "".join(encode_msg(r) for r in self.panel())
        with patch.object(Path, "open", return_value=io.StringIO(lines)), \
                patch.object(Path, "write_text") as write, redirect_stdout(io.StringIO()) as table:
            self.assertEqual(self.runner.main(["--aggregate-only", "--in-jsonl", "dev.jsonl",
                                               "--summary-json", "summary.json"]), 0)
        self.assertIn("Retained/B5", table.getvalue())
        summary = json.loads(write.call_args.args[0])
        self.assertEqual(summary["parity"]["parity_checked"], 4 * 97)
        self.assertEqual(summary["parity"]["false_safe"], 0)
        report = summary["arms"]["G6"]
        self.assertEqual(len(report["pairs"]), 4)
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
        rows[0]["run"]["decisions"] = [logged_step(worker("G6"), step(gap=26.))]
        rows = [r for r in rows if (r["arm"], r["regime"]) != ("B5", "R")]
        with patch.object(self.runner, "iter_jsonl", return_value=rows), redirect_stdout(io.StringIO()):
            arm = self.runner.aggregate_jsonl("dev.jsonl")["arms"]["G6"]
        self.assertEqual(arm["missing_pairs"], [{"episode_id": "0/R/exogenous", "missing": ["B5"]}])
        self.assertEqual(arm["certification"]["b5_retention"], 0.)
        self.assertEqual(arm["certification"]["exposure_bound"]["n_coupling_failures"], 1)
        self.assertIn("b5_retention", arm["certification"]["failed_gates"])

    def test_b5_same_path_prior_swap_rejected_during_aggregation(self):
        server = UnifiedPolicyWorkerServer()
        rows = self.panel()[:2]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "prior.json"
            request = reset("G6", prior_model_path=str(path))
            for i, bias in enumerate((-10., 10.)):
                data = json.dumps(dict(weights=dict(gap_m=0.), bias=bias)).encode()
                path.write_bytes(data)
                if i == 0:
                    manifest = self.runner.policy_seal("G6", request["config"])
                ack = server.handle(request)
                offer = server.handle(step())
                final = server.handle(dict(cmd="feedback", applied=offer["u_selected"]))
                for reply in (ack, offer, final):
                    self.assertEqual(reply["prior_sha256"], hashlib.sha256(data).hexdigest())
                self.assertEqual(final["u_applied"]["brake"] > 0., bool(i))
                rows[i]["seal"] = manifest
                rows[i]["run"].update(config=request["config"], prior_sha256=ack["prior_sha256"],
                                      settings_digest=ack["settings_digest"],
                                      decisions=[dict(observation=step(), offered_trace=offer["trace_digest"],
                                                      receipt=final)])
            # Byte identity is part of the settings even when parsed weights are identical.
            settings = server.executor.settings_digest
            path.write_bytes(data + b"\n")
            server.handle(request)
            self.assertNotEqual(server.executor.settings_digest, settings)
        # The original file is gone. Only the first worker actually loaded the sealed bytes.
        self.runner._recorded_seal("G6", rows[0]["run"], manifest)
        with patch.object(self.runner, "iter_jsonl", return_value=rows), \
                self.assertRaisesRegex(ValueError, "prior_sha256"):
            self.runner.aggregate_jsonl("dev.jsonl")
        rows[1]["run"]["prior_sha256"] = rows[0]["run"]["prior_sha256"]
        rows[1]["run"]["settings_digest"] = rows[0]["run"]["settings_digest"]
        with patch.object(self.runner, "iter_jsonl", return_value=rows), \
                self.assertRaisesRegex(ValueError, "feedback prior"):
            self.runner.aggregate_jsonl("dev.jsonl")

    def test_b6_valid_packets_cannot_be_substituted_into_a_rescue(self):
        rows = self.panel()
        tick = logged_step(worker("G6"), step(gap=26.))
        rows[0]["run"]["decisions"] = [tick]
        with patch.object(self.runner, "iter_jsonl", return_value=rows), redirect_stdout(io.StringIO()):
            verdict = self.runner.aggregate_jsonl("dev.jsonl")["arms"]["G6"]["certification"]
        self.assertEqual(verdict["b5_retention"], 0.)
        self.assertEqual(tick["receipt"]["observation_digest"], canonical_digest(step(gap=26.)))
        tick["observation"] = step(gap=25.)
        with patch.object(self.runner, "iter_jsonl", return_value=rows), \
                self.assertRaisesRegex(ValueError, "logged observation"):
            self.runner.aggregate_jsonl("dev.jsonl")
        # Recomputing just the untrusted observation hash must also fail.
        tick["receipt"]["observation_digest"] = canonical_digest(tick["observation"])
        with self.assertRaisesRegex(ValueError, "worker trace"):
            self.runner._trace([tick], "G6")
        tick = logged_step(worker("G6"), step())
        tick["receipt"]["controller_memory_digest"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "worker trace"):
            self.runner._trace([tick], "G6")
        del tick["offered_trace"]
        with self.assertRaisesRegex(ValueError, "missing offer"):
            self.runner._trace([tick], "G6")

    def test_gate0a_b3_residual_schema_bridge_to_g6(self):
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
