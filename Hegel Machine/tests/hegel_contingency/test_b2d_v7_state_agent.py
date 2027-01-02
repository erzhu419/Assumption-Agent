"""Run the real B0 and V7 control loops on a straight, raycast-visible mock road."""
from contextlib import nullcontext
import json
import math
from pathlib import Path
import struct
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pytest

from hegel_contingency.canonical import canonical_digest
from hegel_contingency.v7 import ObstacleV7, PathConsistentTrackerV7, build_corridor


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts/hegel_contingency"
SAVE = "RouteScenario_42_rep0"
with patch.object(sys, "path", sys.path.copy()):
    sys.path.insert(0, str(SCRIPTS))
    import b2d_state_agent as state
    import b2d_v6_state_agent as v6
    from v7 import b2d_v7_state_agent as live, run_v7_b2ds_cpu_episode as runner


class Point:
    def __init__(self, x=0., y=0., z=0.):
        self.x, self.y, self.z = x, y, z

    def distance(self, p):
        return math.hypot(self.x - p.x, self.y - p.y, self.z - p.z)


def _transform(loc, yaw=0.):
    def translate(p):
        p.x += loc.x
        p.y += loc.y
        return p

    return NS(location=loc, rotation=NS(yaw=yaw), transform=translate,
              get_forward_vector=lambda: Point(1.))


def _control(throttle=0., steer=0., brake=0., **kwargs):
    # CARLA's setters store single precision, including the values fed back to B0.
    return NS(throttle=float(np.float32(throttle)), steer=float(np.float32(steer)),
              brake=float(np.float32(brake)), **kwargs)


def _actor(number, kind, x, y=0.):
    tf = _transform(Point(x, y))
    vehicle = kind.startswith("vehicle.")
    extent = Point(2.4, 1., .85) if vehicle else Point(.3, .3, .45)
    box = NS(location=Point(z=extent.z), extent=extent, rotation=tf.rotation)
    return NS(id=number, type_id=kind, attributes={"role_name": "hero" if number == 1 else ""},
              bounding_box=box, get_transform=lambda: tf, get_location=lambda: tf.location,
              get_velocity=Point, get_acceleration=Point, get_angular_velocity=Point,
              get_control=_control, is_at_traffic_light=lambda: False, get_speed_limit=lambda: 36.)


@pytest.fixture
def scene(monkeypatch, tmp_path):
    ego = _actor(1, "vehicle.ego", 0.)
    road = NS(ego=ego, actors=[ego], hidden=set(), side=-1, signs=[])

    def waypoint(loc):
        left = road.side < 0
        neighbor = NS(lane_width=3.5, lane_type="Driving", lane_id=1 if left else -2,
                      transform=_transform(Point(loc.x, road.side * 3.5), 180. if left else 0.))
        return NS(transform=_transform(loc), lane_id=-1, lane_width=3.5, is_junction=False,
                  get_left_lane=lambda: neighbor if left else None,
                  get_right_lane=lambda: None if left else neighbor,
                  get_landmarks_of_type=lambda *args: road.signs)

    def cast_ray(start, end):
        # The downward LargeMap probe hits ego. Other rays aim at an actor's box.
        target = min(road.actors, key=lambda a: end.distance(a.get_location()))
        label = {"vehicle": "Car", "walker": "Pedestrians", "static": "Static"}
        point = target.get_location()
        hit = NS(label=label[target.type_id.split(".")[0]],
                 location=Point(point.x, point.y, target.bounding_box.location.z))
        if target.id in road.hidden:
            return [hit, NS(label="Wall", location=Point(3., 0., 1.))]
        return [hit]

    world = NS(get_actors=lambda: road.actors, get_map=lambda: NS(get_waypoint=waypoint),
               cast_ray=cast_ray)
    api = NS(Location=Point, VehicleControl=_control, TrafficLightState=NS(Red="Red"),
             LaneType=NS(Driving="Driving"))
    monkeypatch.delenv("SAVE_PATH", raising=False)
    monkeypatch.setattr(state, "GlobalRoutePlanner", None)
    for module in (state, v6):
        monkeypatch.setattr(module, "carla", api)
        monkeypatch.setattr(module, "CarlaDataProvider", NS(get_world=lambda: world))

    def make(arm):
        cls = v6.HegelB2DV6StateAgent if arm == "B0" else live.HegelB2DV7StateAgent
        agent = object.__new__(cls)
        agent.get_metric_info = lambda: {}
        agent._global_plan_world_coord = [(_transform(Point(x)), 4) for x in (0., 60.)]
        config = tmp_path / (arm + ".json")
        key = "arm_name" if arm in ("B0", "B0_NATIVE") else "arm"
        config.write_text(json.dumps({key: arm, "telemetry_dir": str(tmp_path / arm)}))
        agent.setup(str(config) + "+" + SAVE)
        return agent

    road.make = make
    return road


def _bytes(u):
    return struct.pack("ddd", u.throttle, u.steer, u.brake)


def test_native_matches_frozen_b0_through_feedback(scene):
    assert live.get_entry_point() == "HegelB2DV7StateAgent"
    reference, agent = scene.make("B0"), scene.make("B0_NATIVE")
    scene.actors.extend([_actor(2, "vehicle.parked", 15.), _actor(3, "static.prop.barrel", 7., 1.)])
    scene.ego.get_location().y = .35
    for i, speed in enumerate((0., 2., 5., 7., 4., 3.)):
        scene.ego.get_velocity = lambda: Point(speed)
        expected = reference.run_step({}, i * .05)
        actual = agent.run_step({}, i * .05)
        assert _bytes(actual) == _bytes(expected)
        assert agent.planner.controller_memory_digest == reference.planner.controller_memory_digest
        row = agent.telemetry_steps[-1]
        assert row["u_issued"] == row["u_native"] == v6._pedals(actual)
        assert row["u_observed_applied"] is None
        if i:
            assert agent.telemetry_steps[-2]["u_observed_applied"] == v6._pedals(_control())


def test_tracker_only_uses_route_and_b0_target(scene):
    scene.ego.get_location().y = .45
    agent = scene.make("B0_TRACKER_ONLY")
    control = agent.run_step({}, 0.)
    route = agent.last_observation.navigation.navigation_waypoints_local
    expected = PathConsistentTrackerV7().track(route, 0., 10.)
    assert control.steer < 0. and control.throttle > 0.
    assert _bytes(control) == _bytes(_control(**v6._pedals(expected)))
    assert agent.tracker.state["target_speed_mps"] == 10.


def test_native_samples_start_at_ego_between_dense_waypoints(scene):
    scene.ego.get_location().x = .6
    agent = scene.make("B0_TRACKER_ONLY")
    agent.run_step({}, 0.)
    obs = agent.last_observation
    np.testing.assert_allclose(obs.native_trajectory_xy[:, 0], np.arange(5., 31., 5.))
    assert obs.navigation.navigation_waypoints_local[-1][0] == pytest.approx(59.4)


def test_dense_route_supports_full_v7_corridor(scene):
    agent = scene.make("B0_V7_MANEUVER")
    agent._global_plan_world_coord = [(_transform(Point(x)), 4) for x in (0., 70.)]
    agent.run_step({}, 0.)
    obs = agent.last_observation
    end = obs.navigation.navigation_waypoints_local[-1][0]
    assert 65. <= end < 65. + agent.route_sample_step_m
    road = build_corridor(obs)
    assert road.s[-1] == pytest.approx(60.)
    assert np.isfinite(road.y_left_road).all() and np.isfinite(road.y_right_road).all()


@pytest.mark.parametrize("kind,classification,side", [
    ("static.prop.trafficcone01", "traffic_cone", -1),
    ("static.prop.warningaccident", "static_barrier", 1),
    ("vehicle.parked", "stationary_vehicle", -1),
])
def test_bypass_uses_route_when_native_stalls(scene, tmp_path, kind, classification, side):
    # B0 sees a stationary pedestrian at the curb within its 2 m following gap.
    # Only the separate obstruction at 14 m can license a V7 departure.
    scene.side = side
    scene.actors.extend([_actor(2, "walker.pedestrian.0001", 4.6, -1.95 * side),
                         _actor(3, kind, 14.)])
    for arm in ("B0_NATIVE", "B0_TRACKER_ONLY"):
        baseline = scene.make(arm)
        assert baseline.run_step({}, 0.).throttle == 0.
    agent = scene.make("B0_V7_MANEUVER")
    control = agent.run_step({}, 0.)
    obs = agent.last_observation
    obstacle, = [o for o in obs.obstacles if o.classification == classification]
    assert isinstance(obstacle, ObstacleV7) and obstacle.center_xy == (14., 0.)
    assert np.asarray(obs.native_trajectory_xy).shape == (6, 2)
    assert not np.any(obs.native_trajectory_xy)
    assert obs.navigation.navigation_waypoints_local[-1][0] >= 35.
    divider = "double_solid" if side < 0 else "broken_divider"
    assert {divider, "solid_boundary"} <= {m.kind for m in obs.map_polylines}
    if side < 0:
        assert any(c.startswith("opposing:") for c in agent.last_plan.contingencies)
    assert side * control.steer > 0. and control.throttle > 0. and control.brake == 0.
    assert v6._pedals(agent.planner.memory.last_applied) == v6._pedals(control)
    agent.destroy()

    config = json.loads((tmp_path / "B0_V7_MANEUVER.json").read_text())
    data = json.loads((tmp_path / "B0_V7_MANEUVER" / (SAVE + "_telemetry.json")).read_text())
    assert (data["track"], data["arm_name"], data["save_name"]) == ("B2D-S", "B0_V7_MANEUVER", SAVE)
    assert data["config_digest"] == canonical_digest(config)
    row, = data["steps"]
    assert row["worker_binding_digest"] == data["worker_binding_digest"]
    assert row["maneuver_id"] == ("bypass-left" if side < 0 else "bypass-right")
    assert row["maneuver_owner"] == "BYPASS_COMMITTED"
    assert row["verified_return_or_abort"] and not row["verified_progress_recovery"]
    assert not row["legal_hold"] and row["plan_ms"] >= 0.
    assert row["u_native"]["throttle"] == 0. and row["u_issued"] == v6._pedals(control)
    assert classification in [o["cls"] for o in row["crossing_actors_kinematics"]]


def test_no_hidden_or_distant_props(scene):
    scene.actors.extend([_actor(2, "static.prop.trafficcone01", 14.),
                         _actor(3, "static.prop.warningaccident", 51.),
                         _actor(4, "vehicle.parked", 20.)])
    scene.hidden.update((2, 4))
    agent = scene.make("B0_V7_MANEUVER")
    agent.run_step({}, 0.)
    assert not agent.last_observation.obstacles


@pytest.mark.parametrize("line,distance", [("traffic_light_line", 6.), ("stop_sign_line", 5.)])
def test_signal_hold_persists_after_100_ticks(scene, line, distance):
    scene.actors.append(_actor(2, "static.prop.trafficcone01", 14.))
    if line == "traffic_light_line":
        scene.ego.is_at_traffic_light = lambda: True
        scene.ego.get_traffic_light_state = lambda: "Red"
        stop = NS(transform=_transform(Point(distance)))
        scene.ego.get_traffic_light = lambda: NS(get_stop_waypoints=lambda: [stop])
    else:
        scene.signs.append(NS(id="stop", distance=distance))
    agent = scene.make("B0_V7_MANEUVER")
    for tick in range(101):
        issued = agent.run_step({}, tick * .05)
        assert agent.telemetry_steps[-1]["legal_hold"] is True
        assert issued.brake > 0. and issued.throttle == 0.
    assert agent.planner.memory.tick_count == 101
    mark, = [m for m in agent.last_observation.map_polylines if m.kind == line]
    np.testing.assert_allclose(np.asarray(mark.points_xy)[:, 0], distance)


def test_cpu_episode_dry_run(tmp_path, capsys):
    route = tmp_path / "route.xml"
    route.write_text('<routes><route id="42" town="Town01"/></routes>')
    attempt = tmp_path / "attempts" / "trial_42"
    runner.main(["--campaign-root", str(tmp_path), "--route-xml", str(route), "--route-id", "42",
                 "--arm", "B0_V7_MANEUVER", "--attempt-uid", attempt.name,
                 "--repo-root", str(ROOT), "--dry-run"])
    spec = json.loads(capsys.readouterr().out)
    cmd, env = spec["command"], spec["env"]
    flags = dict(zip(cmd[3::2], cmd[4::2]))
    home = "/home/zhengliang01/carla_bench2drive"
    assert cmd[:3] == [home + "/bin/carla_py38", "-u",
                       home + "/Bench2Drive-0.0.4/leaderboard/leaderboard/leaderboard_evaluator.py"]
    assert flags["--track"] == "MAP" and flags["--timeout"] == "120.0"
    assert flags["--routes"] == str(route) and flags["--routes-subset"] == "42"
    assert flags["--agent"] == str(SCRIPTS / "v7/b2d_v7_state_agent.py")
    assert flags["--agent-config"] == str(attempt / "agent_config.json")
    assert flags["--checkpoint"] == str(attempt / "result.json")
    assert flags["--debug-checkpoint"] == str(attempt / "debug.txt")
    assert int(flags["--traffic-manager-port"]) not in range(int(flags["--port"]), int(flags["--port"]) + 3)
    assert spec["attempt_dir"] == str(attempt) and not attempt.exists()
    assert spec["carla_root"] == home + "/bin/carla_cpu_root_shim_nullrhi"
    assert env["CARLA_ROOT"] == str(attempt / "carla") and "-nullrhi" in spec["carla_flags"]
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        assert env[key] == "1"


def test_cpu_retry_uses_only_fresh_evidence(tmp_path, monkeypatch, capsys):
    def evaluate(plan, directory, timeout, cancelled):
        config = json.loads((directory / "agent_config.json").read_text())
        telemetry = Path(config["telemetry_dir"])
        assert telemetry == directory / "telemetry" and not list(telemetry.iterdir())
        crash = directory.name == "first"
        trace = dict(save_name=SAVE, arm_name=config["arm"], config_digest=canonical_digest(config),
                     steps=[dict(verified_progress_recovery=not crash)],
                     summary=dict(p95_plan_ms=99. if crash else 2.))
        (telemetry / (SAVE + "_telemetry.json")).write_text(json.dumps(trace))
        if crash:
            (directory / "runner.log").write_text("Simulator crashed")
            return 1, None
        record = dict(route_id=SAVE, save_name=SAVE, status="Completed",
                      scores=dict(score_composed=80., score_route=100., score_penalty=.8))
        (directory / "result.json").write_text(json.dumps({"_checkpoint": {"records": [record]}}))
        return 0, None

    monkeypatch.setattr(runner, "_launch", evaluate)
    monkeypatch.setattr(runner, "_ports", lambda *args: nullcontext((21000, 21003)))
    route = tmp_path / "route.xml"
    route.write_text('<routes><route id="42" town="Town01"/></routes>')
    assert runner.main(["--campaign-root", str(tmp_path), "--route-xml", str(route),
                        "--route-id", "42", "--arm", "B0_V7_MANEUVER", "--attempt-uid", "first"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["attempt_uid"] == "first_retry1" and summary["failure_origin"] == "completed"
    assert (summary["DS"], summary["RC"], summary["IP"]) == (80., 100., .8)
    assert summary["verified_recoveries"] == 1 and summary["p95_plan_ms"] == 2.
    failed = tmp_path / "attempts/first/evidence.json"
    assert json.loads(failed.read_text())["failure_origin"] == "infra_carla"
