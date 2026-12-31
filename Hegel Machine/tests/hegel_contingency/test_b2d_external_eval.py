"""Offline Bench2Drive registration, scoring and observable-state agent regressions."""
import ast
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch
import xml.etree.ElementTree as ET

import pytest

from hegel_contingency import ipc_protocol as ipc
from hegel_contingency._ed25519_v3 import ed25519_public_key_from_seed, ed25519_verify
from hegel_contingency.canonical import canonical_digest
from hegel_contingency.tree_promotion import _frozen_workers_v43

with patch.object(sys, "path", sys.path.copy()):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/hegel_contingency"))
    import b2d_external_eval as b2d
    import b2d_state_agent as agent


def test_agent_uses_python38_syntax():
    source = Path(agent.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source, feature_version=(3, 8))
    # The 3.8 grammar still parses a PEP 604 union as a bitwise OR.
    assert not any(isinstance(node, (ast.BitOr, ast.Match)) for node in ast.walk(tree))


class _Point:
    def __init__(self, x=0., y=0., z=0.):
        self.x, self.y, self.z = x, y, z

    def distance(self, other):
        return math.dist((self.x, self.y, self.z), (other.x, other.y, other.z))


def _transform(location):
    def translate(point):
        point.x += location.x
        return point

    return SimpleNamespace(location=location, rotation=SimpleNamespace(yaw=0., pitch=0., roll=0.),
                           transform=translate, get_forward_vector=lambda: _Point(1.))


def _actor(number, kind, x):
    tf = _transform(_Point(x))
    box = SimpleNamespace(location=_Point(z=1.), extent=_Point(2., 1., 1.2), rotation=tf.rotation)
    return SimpleNamespace(id=number, type_id=kind, attributes={"role_name": "hero" if number == 1 else ""},
                           bounding_box=box, get_transform=lambda: tf, get_location=lambda: tf.location,
                           get_velocity=lambda: _Point(5.), get_acceleration=_Point,
                           is_at_traffic_light=lambda: False, get_speed_limit=lambda: 36.)


@pytest.fixture
def driver(tmp_path, monkeypatch):
    ego = _actor(1, "vehicle.ego", 0.)
    van = _actor(2, "vehicle.van", 10.)
    hidden = _actor(3, "walker.pedestrian.0001", 16.)

    def cast_ray(start, end):
        # Downward map-origin probe hits ego. The van blocks every walker ray.
        actor = ego if start.x == end.x else van
        return [SimpleNamespace(label="Car", location=actor.get_location())]

    road = SimpleNamespace(get_waypoint=lambda loc: SimpleNamespace(transform=_transform(loc), lane_width=3.5))
    world = SimpleNamespace(get_actors=lambda: [hidden, ego, van], get_map=lambda: road, cast_ray=cast_ray)
    monkeypatch.setattr(agent, "CarlaDataProvider", SimpleNamespace(get_world=lambda: world))
    monkeypatch.setattr(agent, "GlobalRoutePlanner", None)
    monkeypatch.setattr(agent, "carla", SimpleNamespace(Location=_Point, VehicleControl=SimpleNamespace))
    monkeypatch.setenv("SAVE_PATH", str(tmp_path / "metrics"))
    instance = object.__new__(agent.HegelB2DStateAgent)
    instance._global_plan_world_coord = [(_transform(_Point(x)), 4) for x in (0., 40.)]
    instance.get_metric_info = Mock(return_value=dict(
        acceleration=[0., 0., 0.], angular_velocity=[0., 0., 0.], forward_vector=[1., 0., 0.],
        right_vector=[0., 1., 0.], location=[0., 0., 0.], rotation=[0., 0., 0.]))
    return instance


def _agent_config(tmp_path, arm):
    config = dict(arm_name=arm, telemetry_dir=str(tmp_path / "telemetry"))
    pins = _frozen_workers_v43()
    if arm in pins["settings"]:
        config.update(worker_python=sys.executable, policy_config=pins["settings"][arm],
                      expected_settings_digest=pins["settings_digest"][arm])
        if config["policy_config"]["arm"] == "HEGEL_TREE":
            config["expected_tree_sha256"] = pins["tree_artifacts"]["tree_sha256"]
            folder = Path(agent.__file__).resolve().parents[2] / "docs/hegel_contingency/frozen_v4_3_artifacts"
            for key in ("tree_sha256", "tree_file_sha256", "leaf_support_sha256"):
                del config["policy_config"][key]
            config["policy_config"].update(tree_json_path=str(folder / "empty_v3_T1_tree.json"),
                                           leaf_support_path=str(folder / "empty_v3_T1_support.json"))
    path = tmp_path / "agent.json"
    path.write_text(json.dumps(config))
    return str(path) + "+RouteScenario_91_rep0", config


def test_agent_visibility_feedback_and_outputs(driver, tmp_path, monkeypatch):
    path, config = _agent_config(tmp_path, "B0_emg")
    ack = dict(ok=True, schema=ipc.SCHEMA_VERSION, arm="B0_emg", native_backend=dict(backend_id="c99_lattice_v1"),
               settings_digest=config["expected_settings_digest"])
    base = dict(throttle=.3, brake=0., steer=.1, hand_brake=False, reverse=False, manual_gear_shift=False, gear=1)
    selected = dict(base, throttle=0., brake=.8)
    offer = dict(ok=True, u_selected=selected, u_base=base, arbitration_reason="visible_emergency",
                 trigger_activate=True, emergency_active=True)
    worker = Mock()
    worker.request.side_effect = [ack, offer, dict(ok=True)]
    monkeypatch.setenv("HC_NATIVE_CACHE_DIR", str(tmp_path))

    def spawn(worker_python, worker_script):
        assert str(worker_python) == sys.executable and Path(worker_script).name == "contingency_arms.py"
        env = ipc.worker_environment()
        assert env["HC_LATTICE_BACKEND"] == "c99_lattice_v1" and env["HC_REQUIRE_NATIVE_BACKEND"] == "1"
        assert env["HC_NATIVE_CACHE_DIR"] == str(tmp_path)
        return worker

    monkeypatch.setattr(agent, "WorkerProcessClient", spawn)
    assert agent.get_entry_point() == "HegelB2DStateAgent"
    driver.setup(path)
    assert driver.track == agent.Track.MAP
    assert driver.sensors() == [dict(type="sensor.speedometer", reading_frequency=20, id="speed")]
    control = driver.run_step({}, .05)
    driver.destroy()
    worker.close.assert_called_once_with()
    reset, obs, feedback = [call.args[0] for call in worker.request.call_args_list]
    assert reset == dict(cmd="reset", episode_id="RouteScenario_91_rep0", mode="contingency",
                         config=config["policy_config"])
    ipc.validate_step(obs)
    assert set(obs["ego"]) == set(ipc._EGO + ipc._EGO_OPTIONAL)
    assert obs["ego"]["geometry_valid"] and obs["ego"]["speed_limit_mps"] == 10.
    assert obs["route_waypoints_local"] and all(0. < x <= 30. for x, _ in obs["route_waypoints_local"])
    assert obs["visible_front_tracks"] == [dict(kind="occluder", gap_m=6., lateral_m=0., speed_mps=5.)]
    assert obs["front_cues"][0]["kind"] == "occluder"
    ipc.validate_feedback(feedback)
    assert feedback["applied"] == vars(control) == selected
    metrics = tmp_path / "metrics" / driver.save_name / "metric_info.json"
    assert json.loads(metrics.read_text()) == {"0": driver.get_metric_info.return_value}
    data = json.loads((tmp_path / "telemetry" / (driver.save_name + "_telemetry.json")).read_text())
    summary = data["summary"]
    assert data["worker_ack"] == ack and data["steps"][0]["overlay_override"] is True
    assert summary["override_steps"] == summary["total_steps"] == summary["override_rate"] == 1
    assert summary["trigger_activate_steps"] == summary["emergency_active_steps"] == 1
    assert summary["mean_speed_mps"] == 5.
    assert summary["mean_step_ms"] >= summary["p95_plan_ms"] == summary["mean_plan_ms"] >= 0.


@pytest.mark.parametrize("change", [
    dict(ok=1), dict(settings_digest="f" * 64), dict(tree_sha256="f" * 64),
    dict(native_backend=dict(backend_id="python_reference")),
])
def test_agent_rejects_invalid_worker_reset(driver, tmp_path, monkeypatch, change):
    path, config = _agent_config(tmp_path, "V5_full")
    ack = dict(ok=True, schema=ipc.SCHEMA_VERSION, arm="HEGEL_TREE", native_backend=dict(backend_id="c99_lattice_v1"),
               settings_digest=config["expected_settings_digest"], tree_sha256=config["expected_tree_sha256"])
    worker = Mock()
    worker.request.return_value = dict(ack, **change)
    spawn = Mock(return_value=worker)
    monkeypatch.setattr(agent, "WorkerProcessClient", spawn)
    with pytest.raises((RuntimeError, ValueError)):
        driver.setup(path)
    assert Path(spawn.call_args.args[1]).name == "run_carla_dev12_matrix.py"
    worker.close.assert_called_once_with()


def test_basic_agent_uses_dense_plan_without_worker(driver, tmp_path, monkeypatch):
    path, _ = _agent_config(tmp_path, "CARLA_BASIC")
    basic = Mock()
    basic.get_global_planner.return_value = None
    basic.run_step.return_value = SimpleNamespace(throttle=.2, brake=0., steer=0.)
    monkeypatch.setattr(agent, "BasicAgent", Mock(return_value=basic))
    driver.setup(path)
    assert driver.worker is None
    assert driver.run_step({}, .05) is basic.run_step.return_value
    assert len(basic.set_global_plan.call_args.args[0]) > 2
    driver.destroy()


@pytest.mark.parametrize("behavior", ["normal", "cautious"])
def test_behavior_speed_and_junction_evidence(driver, tmp_path, monkeypatch, behavior):
    path, _ = _agent_config(tmp_path, "CARLA_BEHAVIOR_" + behavior.upper())
    constructor = Mock()
    comparator = constructor.return_value
    comparator.run_step.return_value = SimpleNamespace(throttle=.2, brake=0., steer=0.)
    monkeypatch.setattr(agent, "BehaviorAgent", constructor)
    world = agent.CarlaDataProvider.get_world()
    road = world.get_map()
    road.get_waypoint = lambda loc: SimpleNamespace(transform=_transform(loc), lane_width=3.5, is_junction=loc.x >= 4.)
    dense = [(_transform(_Point(i)), 4) for i in range(20)]
    driver.set_global_plan([({}, 4)] * len(dense), dense)
    driver.setup(path + "+RouteScenario_5_rep0")
    driver.run_step({}, .05)
    driver.destroy()
    constructor.assert_called_once_with(driver.hero_actor, behavior=behavior)
    comparator.set_target_speed.assert_called_once_with(30.)
    assert comparator._behavior.max_speed == 30.
    data = json.loads((tmp_path / "telemetry" / "RouteScenario_5_rep0_telemetry.json").read_text())
    assert data["junction_completion"] == (5 + 8) / 20
    assert data["worker_ack"] is None and data["summary"]["override_steps"] == 0


def test_route_cursor_never_rewinds_and_keeps_forward_target(driver):
    driver.route_cursor, driver.route_sample_step_m = 0, 2.
    driver.dense_route = [(SimpleNamespace(transform=_transform(_Point(x))), 4) for x in range(0, 22, 2)]
    driver._local_route(_transform(_Point(8.)))
    assert driver.route_cursor == 4
    driver._local_route(_transform(_Point(2.)))
    assert driver.route_cursor == 4
    _, forward = driver._local_route(_transform(_Point(25., 3.)))
    assert forward and 0. < forward[0][0] <= 30. and forward[0][1] < 0.


_SCENARIOS = ("HighwayCutIn", "Accident", "HardBreakRoute", "InvadingTurn", "T_Junction")
_SEED = bytes(range(32))


def _xml(path, ids, scenarios=_SCENARIOS, *, y_offset=0.):
    root = ET.Element("routes")
    towns = ["Town%02d" % i for i in (1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 15)]
    for i, rid in enumerate(ids):
        town = towns[i % 12] if i < 60 else towns[9 + i % 3]
        route = ET.SubElement(root, "route", id=str(rid), town=town)
        ET.SubElement(ET.SubElement(route, "waypoints"), "position", x=str(i), y=str(y_offset), z="0")
        ET.SubElement(ET.SubElement(route, "scenarios"), "scenario", type=scenarios[i % len(scenarios)])
    ET.ElementTree(root).write(path)
    return path


@pytest.fixture
def official(tmp_path):
    return _xml(tmp_path / "official.xml", range(220))


def _record(rid):
    name = f"RouteScenario_{rid}_rep0"
    return dict(route_id=name, save_name=f"{name}_Town01_run", status="Perfect",
                scores=dict(score_composed=100., score_route=100., score_penalty=1.),
                infractions=dict(min_speed_infractions=[]))


def _json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _shard(path, rows, status="Finished"):
    return _json(path, dict(entry_status=status, _checkpoint=dict(records=rows, progress=[len(rows)] * 2)))


def test_xml_order_disjoint_filter_and_duplicates(tmp_path, official):
    dev = _xml(tmp_path / "val.xml", [2, 901, 219, 900, 902], y_offset=500.)
    parsed = b2d.parse_bench2drive_xml(dev)
    assert parsed[0] == dict(route_id="2", town="Town01", scenario_types=["HighwayCutIn"])
    with pytest.raises(ValueError, match="overlap"):
        b2d.assert_routes_disjoint_from_official(dev, official)
    out = tmp_path / "nested" / "dev.xml"
    summary = b2d.filter_disjoint_xml(dev, official, out, max_routes=2)
    assert summary == b2d.assert_routes_disjoint_from_official(out, official)
    assert summary["overlap_count"] == 0 and summary["dev_count"] == 2
    assert summary["min_official_clearance_m"] >= 500.
    assert [r["route_id"] for r in b2d.parse_bench2drive_xml(out)] == ["901", "900"]
    assert ET.parse(out).find("route/waypoints/position").get("x") == "1"
    with pytest.raises(ValueError, match="duplicate"):
        b2d.parse_bench2drive_xml(_xml(tmp_path / "duplicate.xml", [1, 1]))
    with pytest.raises(ValueError, match="overwrite"):
        b2d.filter_disjoint_xml(dev, official, official)


def _geom_xml(path, entries):
    root = ET.Element("routes")
    for rid, town, waypoints, triggers in entries:
        route = ET.SubElement(root, "route", id=str(rid), town=town)
        wps = ET.SubElement(route, "waypoints")
        for x, y in waypoints:
            ET.SubElement(wps, "position", x=str(x), y=str(y), z="0")
        scens = ET.SubElement(route, "scenarios")
        for i, (tx, ty) in enumerate(triggers):
            sc = ET.SubElement(scens, "scenario", name=f"S_{i}", type="HardBreakRoute")
            ET.SubElement(sc, "trigger_point", x=str(tx), y=str(ty), z="0")
    ET.ElementTree(root).write(path)
    return path


def test_geographic_clearance_rejects_devtest_segment_trigger_and_cohort_overlap(tmp_path):
    off = _geom_xml(tmp_path / "off.xml", [
        ("2539", "Town12", [(0., 0.), (400., 0.)], [(150., 0.)]),
    ])
    # Zero ID overlap, 0.30 m waypoint proximity (like routes_devtest.xml)
    near_wp = _geom_xml(tmp_path / "near_wp.xml", [
        ("9001", "Town12", [(10., 0.30), (50., 0.30)], []),
    ])
    with pytest.raises(ValueError, match="FIREWALL_VIOLATION"):
        b2d.assert_routes_disjoint_from_official(near_wp, off, min_clearance_m=100.)
    # Segment crossing with far endpoints (endpoints 200 m away, mid-segment crosses at 0 m)
    crossing = _geom_xml(tmp_path / "crossing.xml", [
        ("9002", "Town12", [(200., -200.), (200., 200.)], []),
    ])
    with pytest.raises(ValueError, match="FIREWALL_VIOLATION"):
        b2d.assert_routes_disjoint_from_official(crossing, off, min_clearance_m=100.)
    # Scenario trigger 0.50 m from official trigger despite far waypoints
    near_trig = _geom_xml(tmp_path / "near_trig.xml", [
        ("9003", "Town12", [(0., 500.), (400., 500.)], [(150., 0.50)]),
    ])
    with pytest.raises(ValueError, match="FIREWALL_VIOLATION"):
        b2d.assert_routes_disjoint_from_official(near_trig, off, min_clearance_m=100.)
    # Sealed cohort manifest overlap via upstream_extension.route
    manifest = _json(tmp_path / "cohort.json", dict(corridors=[dict(
        town="Town12",
        route=[[1000., 1000., 0.], [1100., 1000., 0.]],
        upstream_extension=dict(route=[[900., 1000., 0.], [980., 1000., 0.]]),
    )]))
    near_cohort = _geom_xml(tmp_path / "near_cohort.xml", [
        ("9004", "Town12", [(940., 1030.), (960., 1030.)], []),
    ])
    with pytest.raises(ValueError, match="cohort clearance"):
        b2d.assert_routes_disjoint_from_official(
            near_cohort, off, min_clearance_m=100., excluded_manifests=[manifest],
        )
    # Mixed source XML filters down strictly to the clean route
    mixed = _geom_xml(tmp_path / "mixed.xml", [
        ("9001", "Town12", [(10., 0.30), (50., 0.30)], []),
        ("9004", "Town12", [(940., 1030.), (960., 1030.)], []),
        ("9005", "Town12", [(2500., 2500.), (2600., 2500.)], [(2550., 2500.)]),
    ])
    out = tmp_path / "clean.xml"
    summary = b2d.filter_disjoint_xml(
        mixed, off, out, min_clearance_m=100., excluded_xmls=[near_wp], excluded_manifests=[manifest],
    )
    assert [r["route_id"] for r in b2d.parse_bench2drive_xml(out)] == ["9005"]
    assert summary["min_official_clearance_m"] > 2000.
    assert summary["min_cohort_clearance_m"] > 1500.
    assert str(manifest) in summary["excluded_manifest_sha256s"]


def test_twenty_shards_exact_town_balance(tmp_path, official):
    parts = b2d.split_xml_balanced(official, tmp_path / "shards", 20)
    assert len(parts) == 20
    counts, ids = [], []
    for part in parts:
        rows = b2d.parse_bench2drive_xml(part["path"])
        assert len(rows) == part["count"] == 11
        ids.extend(r["route_id"] for r in rows)
        counts.append(Counter(r["town"] for r in rows))
    assert Counter(ids) == Counter(map(str, range(220)))
    towns = set().union(*counts)
    assert len(towns) == 12
    for town in towns:
        values = [c[town] for c in counts]
        assert max(values) - min(values) <= 1


def _registration(official, **overrides):
    settings = _frozen_workers_v43()["settings_digest"]["B0"]
    args = dict(
        signing_key=_SEED, controller_commit="f563f90f2", frozen_controller_digests={"track_s.py": "1" * 64},
        bench2drive_file_digests={"leaderboard_evaluator.py": "2" * 64, "scenario_runner.py": "3" * 64},
        comparator_roster={"B0": dict(config_digest="4" * 64, settings_digest=settings, seed=419)},
        separate_storage_root=official.parent / "external", outcome_embargo_policy="Seal until all arms finish",
    )
    return b2d.build_external_registration(official, **dict(args, **overrides))


def test_registration_signature_independent_key_and_tamper(official, tmp_path):
    reg = _registration(official)
    key = ed25519_public_key_from_seed(_SEED)
    assert b2d.verify_external_registration(reg, key.hex())
    unsigned = deepcopy(reg)
    signature = bytes.fromhex(unsigned.pop("signature"))
    assert ed25519_verify(key, bytes.fromhex(canonical_digest(unsigned)), signature)
    assert reg["schema"] == "bench2drive-external-registration/1"
    assert reg["track"] == "B2D-S" and reg["input_access_audit"]["sensor_only_compliant"] is False
    assert "World.cast_ray" in reg["input_access_audit"]["apis"]
    assert reg["expected_route_count"] == 220
    assert reg["expected_route_ids_digest"] == canonical_digest(sorted(map(str, range(220))))
    assert reg["official_xml_sha256"] == sha256(official.read_bytes()).hexdigest()
    assert reg["no_tuning_on_official_results"] is True
    assert reg["carla_version"] == "0.9.15"
    assert reg["predeclared_metrics"] == list(b2d.PREDECLARED_METRICS)
    assert reg["adapter_digests"]["b2d_state_agent.py"] == sha256(Path(agent.__file__).read_bytes()).hexdigest()
    changed = deepcopy(reg)
    changed["comparator_roster"]["B0"]["seed"] += 1
    with pytest.raises(ValueError, match="signature"):
        b2d.verify_external_registration(changed)
    with pytest.raises(ValueError, match="public key"):
        b2d.verify_external_registration(reg, ed25519_public_key_from_seed(bytes(32)).hex())
    with pytest.raises(ValueError):
        b2d.verify_external_registration(dict(reg, no_tuning_on_official_results=False))
    with pytest.raises(ValueError, match="audit"):
        _registration(official, track="B2D-N")
    sensor = _registration(official, track="B2D-N", adapter_digests={"sensor_agent.py": "5" * 64},
                           input_access_audit=dict(apis=[], sensors=["sensor.camera.rgb"], sensor_only_compliant=True),
                           comparator_roster={"VAD": dict(config_digest="6" * 64, settings_digest="7" * 64, seed=419)})
    assert b2d.verify_external_registration(sensor)
    with pytest.raises(ValueError, match="220"):
        _registration(_xml(tmp_path / "short.xml", range(219)))
    other = _xml(tmp_path / "other.xml", reversed(range(220)))
    with pytest.raises(ValueError, match="XML"):
        b2d.merge_and_score_b2d_arm([], other, registration=reg, arm_name="B0")


def test_exact_bijection_and_partial_denominator(tmp_path, official):
    first = _shard(tmp_path / "first.json", [_record(i) for i in range(0, 220, 2)])
    second = _shard(tmp_path / "second.json", [_record(i) for i in range(1, 220, 2)])
    report = b2d.merge_and_score_b2d_arm([second, first], official)
    assert report["complete"] and report["route_count"] == len(report["per_route"]) == 220
    assert report["success_rate"] == 1. and report["driving_score"] == 100.
    assert report["driving_efficiency"] is None
    assert report["traffic_signs_scoring"] == "scenario_only" and not report["ability_scores_exact"]
    assert len(report["missing_junction_route_ids"]) == 44
    partial = b2d.merge_and_score_b2d_arm([first], official, require_complete=False)
    assert partial["route_count"] == 110 and not partial["complete"]
    assert partial["driving_score"] == 100. and partial["success_rate"] == 1.
    with pytest.raises(ValueError, match="identical"):
        b2d.paired_route_comparison(report, partial)
    with pytest.raises(ValueError, match="duplicate"):
        b2d.merge_and_score_b2d_arm([first, second, first], official)


@pytest.mark.parametrize("bad", [
    "missing", "duplicate", "extra", "rep1", "Failed - Agent couldn't be set up", "Failed - Simulation crashed",
    "Failed - Agent crashed", "Started", "Failed", "Crashed", "shard_crash", "unfinished_progress",
])
def test_reject_nonbijective_and_unfinished(tmp_path, official, bad):
    rows = [_record(i) for i in range(220)]
    if bad == "missing":
        rows.pop()
    elif bad == "duplicate":
        rows[-1]["route_id"] = "0"  # canonical alias of RouteScenario_0_rep0
    elif bad == "extra":
        rows.append(_record(220))
    elif bad == "rep1":
        rows[-1]["route_id"] = "RouteScenario_219_rep1"
    elif bad not in ("shard_crash", "unfinished_progress"):
        rows[-1]["status"] = bad
    path = _shard(tmp_path / "shard.json", rows, "Crashed" if bad == "shard_crash" else "Finished")
    if bad == "unfinished_progress":
        _json(path, {"_checkpoint": dict(records=rows, progress=[219, 220])})
    with pytest.raises(ValueError):
        b2d.merge_and_score_b2d_arm([path], official)
    if bad in ("shard_crash", "unfinished_progress"):
        preview = b2d.merge_and_score_b2d_arm([path], official, require_complete=False)
        assert not preview["complete"] and preview["unfinished_shards"] == [str(path)]


def test_accepts_legitimate_driving_failure_terminal_statuses(tmp_path, official):
    rows = [_record(i) for i in range(220)]
    rows[0].update(status="Failed - Agent got blocked", scores=dict(score_composed=16.6, score_route=54.4, score_penalty=.3))
    rows[1].update(status="Failed - Agent deviated from the route", scores=dict(score_composed=32.9, score_route=41.1, score_penalty=.8))
    rows[2].update(status="Failed - Route timed out", scores=dict(score_composed=40.0, score_route=40.0, score_penalty=1.0))
    rows[3].update(status="Failed - TickRuntime", scores=dict(score_composed=52.9, score_route=52.9, score_penalty=1.0))
    path = _shard(tmp_path / "shard.json", rows)
    report = b2d.merge_and_score_b2d_arm([path], official)
    assert report["complete"] is True and report["route_count"] == 220
    assert report["success_rate"] == pytest.approx(216 / 220)
    for rid in ("0", "1", "2", "3"):
        assert report["per_route"][rid]["success"] is False


def _telemetry(folder, record, speeds, *, config="4" * 64):
    name = record["save_name"]
    ack = dict(ok=True, arm="B0", settings_digest=_frozen_workers_v43()["settings_digest"]["B0"],
               native_backend=dict(backend_id="c99_lattice_v1"))
    steps = [dict(step=i, speed_mps=speed, overlay_override=i > 0, trigger_activate=i == 1,
                  emergency_active=i == 2, plan_ms=1. + i, step_ms=4. + i) for i, speed in enumerate(speeds)]
    return _json(folder / f"{name}_telemetry.json", dict(
        save_name=name, arm_name="B0", track="B2D-S", config_digest=config, steps=steps,
        worker_ack=ack, summary=dict(total_steps=len(steps)), junction_completion=.75))


def test_registered_telemetry_checks_every_route(tmp_path, official):
    rows = [_record(i) for i in range(220)]
    result = _shard(tmp_path / "shard.json", rows)
    folder = tmp_path / "telemetry"
    for record in rows:
        _telemetry(folder, record, [6.])
    registration = _registration(official)

    def score():
        return b2d.merge_and_score_b2d_arm([result], official, telemetry_dir=folder, registration=registration,
                                           public_key_hex=registration["public_key_hex"], arm_name="B0")

    report = score()
    assert report["mean_speed_mps"] == 6. and report["total_steps"] == 220
    assert report["ability_scores"]["mean"] == 1. and report["ability_scores_exact"]
    assert report["registration_digest"] == canonical_digest(registration)
    record = rows[99]  # final ID in lexical order
    path = _telemetry(folder, record, [6.], config="0" * 64)
    with pytest.raises(ValueError, match="config_digest"):
        score()
    path = _telemetry(folder, record, [6.])
    data = json.loads(path.read_text())
    data["worker_ack"]["settings_digest"] = "0" * 64
    _json(path, data)
    with pytest.raises(ValueError, match="settings_digest"):
        score()
    data["worker_ack"] = None
    _json(path, data)
    with pytest.raises(ValueError, match="worker_ack"):
        score()


def test_metrics_paired_deltas_and_pooled_telemetry(tmp_path):
    xml = _xml(tmp_path / "sample.xml", range(5))
    rows = [_record(i) for i in range(5)]
    rows[0]["infractions"] = dict(min_speed_infractions=["at 40%", "at 80.0%", "at 1001%"])
    rows[1].update(status="Completed", scores=dict(score_composed=60., score_route=90., score_penalty=.6),
                   infractions=dict(collisions_vehicle=["one", "two"], min_speed_infractions=["at 100%"]))
    rows[2].update(status="Completed", infractions=dict(collisions_pedestrian=["one"]))
    rows[4].update(status="Completed", infractions=dict(collisions_layout=["wall"]))
    folder = tmp_path / "telemetry"
    for i, row in enumerate(rows):
        _telemetry(folder, row, [8., 10., 12.] if i == 0 else [5.])
    base = b2d.merge_and_score_b2d_arm(_shard(tmp_path / "base.json", rows), xml,
                                      telemetry_dir=folder, require_complete=False)
    assert base["driving_score"] == 92. and base["route_completion"] == 98.
    assert base["infraction_penalty"] == pytest.approx(.92)
    assert base["success_rate"] == .4 and base["driving_efficiency"] == 80.
    assert base["efficiency_route_count"] == 2
    assert base["collision_breakdown"] == dict.fromkeys(b2d.INFRACTIONS, 0) | dict(
        collisions_pedestrian=1, collisions_vehicle=2, collisions_layout=1)
    # The sign route failed the collision criterion but cleared the junction.
    assert base["ability_scores"] == dict(Merging=1., Overtaking=0., Emergency_Brake=0.,
                                          Give_Way=1., Traffic_Signs=.5, mean=.5)
    assert base["traffic_signs_scoring"] == "scenario_and_junction"
    assert base["overlay_activation_rate"] == 2 / 7
    assert base["trigger_rate"] == base["emergency_rate"] == 1 / 7
    assert base["mean_plan_ms"] == 10 / 7 and base["p95_plan_ms"] == 3.
    assert base["mean_step_ms"] == 31 / 7 and base["mean_speed_mps"] == 50 / 7
    assert base["per_route"]["0"]["mean_speed_mps"] == 10.

    candidate = [_record(i) for i in range(5)]
    candidate[0].update(status="Completed", infractions=dict(red_light=["red"]))
    for i, row in enumerate(candidate):
        _telemetry(folder, row, [8.] if i == 0 else [6.])
    cand = b2d.merge_and_score_b2d_arm(_shard(tmp_path / "cand.json", candidate[::-1]), xml,
                                      telemetry_dir=folder, require_complete=False)
    paired = b2d.paired_route_comparison(base, cand)
    assert (paired["wins_sr"], paired["losses_sr"], paired["ties_sr"]) == (3, 1, 1)
    assert paired["delta_ds"] == 8. and paired["delta_rc"] == 2. and paired["delta_sr"] == .4
    assert paired["delta_collisions_ped"] == -1 and paired["delta_collisions_veh"] == -2
    assert paired["delta_collisions_layout"] == -1 and paired["per_route"]["1"]["delta_ds"] == 40.
    assert paired["delta_mean_speed_mps"] == .4 and paired["slowdown_burden_ratio"] == 2 / 30


def test_overlapping_abilities_strict_junction_and_non_speed_infraction(tmp_path):
    xml = _xml(tmp_path / "sample.xml", [12, 13], ["PedestrianCrossing", "EnterActorFlow"])
    a, b = _record(12), _record(13)
    a["scores"]["score_route"] = 75.
    b["infractions"]["scenario_timeouts"] = ["timeout"]
    report = b2d.merge_and_score_b2d_arm(_shard(tmp_path / "sample.json", [a, b]), xml,
                                        require_complete=False, junction_completions={"12": .75, "13": .5})
    assert report["success_rate"] == .5
    scores = report["ability_scores"]
    assert scores["Emergency_Brake"] == 1. and scores["Merging"] == 0. and scores["Traffic_Signs"] == .5
    assert scores["Give_Way"] is None and scores["mean"] is None


def test_metric_info_smoothness_and_cli(tmp_path):
    xml = _xml(tmp_path / "sample.xml", [7])
    record = _record(7)
    shard = _shard(tmp_path / "one.json", [record])
    metric = dict(acceleration=[0., 0., 0.], angular_velocity=[0., 0., 0.], forward_vector=[1., 0., 0.],
                  right_vector=[0., 1., 0.], location=[0., 0., 0.], rotation=[0., 0., 0.])
    frames = {i: metric if i < 20 else dict(metric, acceleration=[3., 0., 0.]) for i in range(40)}
    _json(tmp_path / record["save_name"] / "metric_info.json", frames)
    out = tmp_path / "report.json"
    b2d.main(["--score-arm", str(shard), "--official-xml", str(xml), "--allow-partial",
              "--metric-dir", str(tmp_path), "--out", str(out)])
    report = json.loads(out.read_text())
    assert report["driving_smoothness"] == .5 and report["route_count"] == 1
    b2d.main(["--compare-arms", str(out), str(out), "--out", str(tmp_path / "comparison.json")])
    comparison = json.loads((tmp_path / "comparison.json").read_text())
    assert comparison["ties_sr"] == 1 and comparison["slowdown_burden_ratio"] is None
