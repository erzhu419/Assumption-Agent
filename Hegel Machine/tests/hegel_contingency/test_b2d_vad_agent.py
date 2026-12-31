"""Offline B2D-N replay, sensor isolation and real frozen-worker integration."""
import ast
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "hegel_contingency"
ARTIFACTS = ROOT / "docs" / "hegel_contingency" / "frozen_v4_3_artifacts"
with patch.object(sys, "path", sys.path.copy()):
    sys.path.insert(0, str(SCRIPTS))
    import b2d_vad_agent as agent
    from hegel_contingency import ipc_protocol as ipc
    from hegel_contingency.track_n_vad import Command, CommandReceipt, VadContingencyAdapter

ARMS = ("VAD", "VAD_DISABLED", "VAD_B0_emg", "VAD_V5_full")
POSES = {
    "CAM_FRONT": (.8, 0., 0., 70), "CAM_FRONT_LEFT": (.27, -.55, -55., 70),
    "CAM_FRONT_RIGHT": (.27, .55, 55., 70), "CAM_BACK": (-2., 0., 180., 110),
    "CAM_BACK_LEFT": (-.32, -.55, -110., 70), "CAM_BACK_RIGHT": (-.32, .55, 110., 70),
}
SENSORS = tuple(POSES) + ("IMU", "GPS", "SPEED")
EXTRAS = ("bev", "metric_info", "actors", "actor_list", "world", "ground_truth",
          "hidden_actors", "scenario_actors", "oracle_pose", "future_path")


def test_python38_and_privilege_audit():
    source = Path(agent.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source, feature_version=(3, 8))
    for word in ("CarlaDataProvider", "get_actors", "cast_ray", "bounding_box", "hidden_actors"):
        assert word not in source
    metrics = []
    for node in ast.walk(tree):
        assert not isinstance(node, ast.BitOr)
        if isinstance(node, ast.keyword):
            assert node.arg != "slots"
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            assert node.value.id not in ("list", "dict", "set", "tuple", "frozenset")
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert node.value not in EXTRAS
        if isinstance(node, ast.Attribute) and node.attr == "get_metric_info":
            metrics.append(node)
    assert len(metrics) == 1
    logger = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "_log")
    assert metrics[0] in ast.walk(logger)


def test_freeze():
    result = subprocess.run([sys.executable, str(SCRIPTS / "check_freeze.py")], cwd=ROOT,
                            text=True, capture_output=True, check=True)
    assert "PASS" in result.stdout


def test_grid_and_spec_pins():
    if sys.version_info >= (3, 10):
        from hegel_contingency.lattice import GRID_V3
        assert agent.GRID_V3 == GRID_V3
    assert len(agent._CONTRACTS) == 96 and "base" not in agent._CONTRACTS
    for dv in (4.5, 5.5, 6.5, 8.):
        for lateral in (-.4, -.25, -.15, 0., .15, .25, .4):
            key = "dv{:g}/y{:g}/yield".format(dv, lateral)
            assert agent._CONTRACTS[key] == agent.PreventiveContract(key, dv, lateral, 1.)
    assert agent.PERCEPTION_ADAPTER_VERSION == "vad-pts-bbox-sensor-only/2"
    digest = agent.perception_adapter_digest()
    assert digest == agent.canonical_digest(agent.PERCEPTION_ADAPTER_SPEC)
    assert digest == "995e893713040d7988e2725a52a98cdb6a4fbb43489f5f23af2b528ecc752e23"
    assert digest == agent.perception_adapter_digest(.35) != agent.perception_adapter_digest(.4)


def test_exact_sensors_even_in_benchmark_mode(monkeypatch):
    monkeypatch.setenv("IS_BENCH2DRIVE", "1")
    assert agent.get_entry_point() == "HegelB2DVadAgent"
    sensors = object.__new__(agent.HegelB2DVadAgent).sensors()
    assert tuple(s["id"] for s in sensors) == SENSORS
    for row, (name, (x, y, yaw, fov)) in zip(sensors, POSES.items()):
        assert row == dict(id=name, type="sensor.camera.rgb", x=x, y=y, z=1.6, roll=0.,
                           pitch=0., yaw=yaw, width=1600, height=900, fov=fov)
    for sensor, kind, period in zip(sensors[6:8], ("imu", "gnss"), (.05, .01)):
        assert sensor == dict(id=sensor["id"], type="sensor.other." + kind, x=-1.4, y=0., z=0.,
                              roll=0., pitch=0., yaw=0., sensor_tick=period)
    assert sensors[8] == dict(id="SPEED", type="sensor.speedometer", reading_frequency=20)


def _frame(i=0, speed=7.):
    data = {name: (i, np.full((2, 3, 4), n, np.uint8)) for n, name in enumerate(POSES)}
    data.update(SPEED=(i, {"speed": speed}), IMU=(i, np.array([0.] * 6 + [np.pi / 2])),
                GPS=(i, np.array([42., 2., 0.])))
    return data


def _box(x, y, length=4., vx=0., vy=0.):
    return [x, y, 0., 1.8, length, 1.6, 0., vx, vy]


def _detections(boxes=(), labels=(), scores=None, **extra):
    return dict(boxes_3d=np.asarray(boxes, float).reshape(-1, 9), labels_3d=np.asarray(labels, int),
                scores_3d=np.full(len(labels), .9) if scores is None else np.asarray(scores), **extra)


def _lane(scores=(.95, .85), labels=(0, 2)):
    return dict(map_pts_3d=np.array([[[-1.8, -4], [-1.8, 4]], [[1.8, -4], [1.8, 4]]]),
                map_labels_3d=np.array(labels), map_scores_3d=np.array(scores))


def _observation(**fields):
    return agent.vad_pts_bbox_to_hc_obs(
        100000000, 7., -.25, .1, [1., 8.], np.arange(1, 7)[:, None] * [.2, 3.5], **fields)


def test_perception_window_edges_classes_velocities_and_digests():
    boxes = [_box(-6.5, 34.4, vx=3., vy=4.), _box(2.6, 18., 5., vy=.5),
             _box(1.3, 6., 1.), _box(0., 8., .5), _box(-2.2, -12., 4., vy=9.),
             _box(5.5, -4.5), _box(1.2, 0.), _box(5.51, 0.), _box(0., 4.4),
             _box(0., -4.4), _box(2.21, -8.), _box(0., 34.41), _box(6.51, 9.),
             _box(0., 12.), _box(0., 13.), _box(0., 14.), _box(0., 15.)]
    labels = [0, 1, 3, 7, 2, 3, 3, 3, 0, 0, 0, 0, 0, 4, 6, 8, 7]
    scores = np.array([.35] + [.9] * 15 + [.349], np.float32)
    obs = _observation(**_detections(boxes, labels, scores, **_lane()))
    ipc.validate_step(obs)
    assert [p["sensor"] for p in obs["packets"]] == ["speed", "front", "rear", "lidar", "route"]
    assert all(p["arrival_ns"] == p["capture_ns"] == obs["decision_ns"] for p in obs["packets"])
    assert obs["ego"]["geometry_source"] == "perception" and obs["ego"]["geometry_valid"]
    assert obs["ego"]["lane_width_m"] == 3.6
    assert obs["route_waypoints_local"][0] == [3.5, .2]
    front = obs["visible_front_tracks"]
    assert [t["kind"] for t in front] == ["vehicle", "occluder", "cyclist", "pedestrian"]
    assert front[0] == dict(kind="vehicle", gap_m=30., speed_mps=5., lateral_m=-6.5)
    assert front[1]["gap_m"] == pytest.approx(13.1)
    assert obs["front_cues"] == [dict(kind="occluder", score=pytest.approx(.9))]
    assert obs["visible_rear_tracks"] == [dict(kind="vehicle", gap_m=7.6, speed_mps=9., lateral_m=-2.2)]
    assert [t["lateral_m"] for t in obs["visible_side_tracks"]] == [1.3, 5.5]
    cones = _observation(**_detections([_box(0., 9.), _box(5.5, -4.5), _box(0., -9.)], [5, 5, 5]))
    assert cones["visible_front_tracks"] == cones["visible_side_tracks"] == cones["visible_rear_tracks"] == []
    front[0]["speed_mps"] = 0.
    with pytest.raises(ValueError, match="digest"):
        ipc.validate_step(obs)


@pytest.mark.parametrize("lane", [{}, _lane(scores=(.2, .95)), _lane(labels=(3, 4)),
                                  _lane(labels=(5, 2)), _lane(scores=(.9, 0.)),
                                  dict(_lane(), map_labels_3d=None), dict(_lane(), map_scores_3d=None)])
def test_missing_unreliable_or_non_lane_map_falls_back(lane):
    data = _detections([_box(2., 9., 5.), _box(0., 12., 5.), _box(-3., 17.)], [0, 1, 2], **lane)
    data["boxes_3d"] = data["boxes_3d"][:, :7]
    obs = _observation(**data)
    ego = obs["ego"]
    assert not ego["geometry_valid"]
    assert (ego["left_boundary_m"], ego["right_boundary_m"], ego["lane_width_m"]) == (-1.75, 1.75, 3.5)
    assert [t["kind"] for t in obs["visible_front_tracks"]] == ["occluder", "vehicle", "occluder"]
    assert all(t["speed_mps"] == 0. for t in obs["visible_front_tracks"])
    assert len(obs["front_cues"]) == 2


class Replay:
    def __init__(self):
        self.features = []
        self.detections = _detections()
        self.displacement = [.25, 3.75]

    def infer(self, sensors, timestamp_ns, ego_lcf_feat_8):
        assert set(sensors) == set(SENSORS)
        assert all(np.asarray(v).dtype.kind in "iuf" for v in sensors.values())
        assert timestamp_ns == len(self.features) * 50000000
        self.features.append(ego_lcf_feat_8)
        predictions = np.tile(self.displacement, (6, 6, 1)).astype(np.float32)
        predictions[0] = 0.
        return dict(command_near=4, local_command_xy=[4., 12.], ego_fut_preds=predictions,
                    pts_bbox=self.detections)


def _config(tmp_path, arm, **changes):
    config = dict(arm=arm, telemetry_dir=str(tmp_path / arm))
    if arm in ARMS[2:]:
        config["worker_python"] = os.environ.get("HC_TEST_WORKER_PYTHON", sys.executable)
    if arm == "VAD_V5_full":
        config.update(tree_json=str(ARTIFACTS / "empty_v3_T1_tree.json"),
                      leaf_support_json=str(ARTIFACTS / "empty_v3_T1_support.json"))
    config.update(changes)
    path = tmp_path / (arm + ".json")
    path.write_text(json.dumps(config))
    return str(path) + "+RouteScenario_42_rep0"


@pytest.fixture
def start(tmp_path, tmp_path_factory, monkeypatch):
    monkeypatch.setattr(agent, "carla", None)
    monkeypatch.delenv("SAVE_PATH", raising=False)
    monkeypatch.setenv("HC_NATIVE_CACHE_DIR", str(tmp_path_factory.getbasetemp() / "hc-native"))
    active = []

    def create(arm, **changes):
        instance = object.__new__(agent.HegelB2DVadAgent)
        instance.get_metric_info = Mock(return_value={})
        instance.vad_backend = Replay()
        instance.setup(_config(tmp_path, arm, **changes))
        active.append(instance)
        assert instance.track == agent.Track.SENSORS
        assert (instance.worker is not None) == (arm in ARMS[2:])
        return instance

    yield create
    for instance in active:
        if instance.vad_backend is not None:
            instance.destroy()


def _trace(instance, count, variant=0, hazard=False):
    rng = np.random.default_rng(42)
    frames = rng.integers(0, 256, size=(count, 5, 6, 3), dtype=np.uint8)
    if variant == 1:
        frames.fill(0)
    elif variant == 2:
        frames = frames[rng.permutation(count)]
    trace = []
    backend = instance.vad_backend
    instance.get_metric_info.side_effect = lambda: {"different": variant, "tick": instance.step}
    for i, image in enumerate(frames):
        backend.displacement = [.05 * (i % 5 - 2), 3.75]
        if hazard and 4 <= i <= 6:
            backend.detections = _detections([_box(0., 6.4), _box(2., 1.)], [0, 3])
        else:
            backend.detections = _detections()
        data = _frame(i)
        data.update({key: {"dummy": variant + i} for key in EXTRAS})
        data["bev"] = (i, image)
        control = instance.run_step(data, 1000. + i * .05000000001)
        adapter = instance.adapter
        receipt = adapter.last_receipt
        assert type(control) is Command and type(receipt) is CommandReceipt
        assert receipt.u_applied == control
        receipt.verify_trace(causal_state=adapter.last_causal_state)
        assert backend.features[-1] == (trace[i - 10][0].steer if i >= 10 else 0.)
        trace.append((control, receipt, adapter.controller_memory_digest, adapter.ego_lcf_feat_8))
    assert instance.get_metric_info.call_count == count
    instance.destroy()
    # Preserve signed zero and every binary64 bit in addition to comparing receipts.
    return [(agent.canonical_digest(asdict(c)), agent.canonical_digest(asdict(r)), memory, feature.hex())
            for c, r, memory, feature in trace]


@pytest.mark.parametrize("arm", ARMS)
def test_blanking_permutation_and_diagnostics_are_one_way(start, arm):
    traces = [_trace(start(arm), 16, variant, hazard=True) for variant in range(3)]
    assert traces[0] == traces[1] == traces[2]


def test_clear_road_rollover_bit_identity_with_real_v5(start):
    base, disabled, active = [start(arm) for arm in ("VAD", "VAD_DISABLED", "VAD_V5_full")]
    assert [a.adapter.mode for a in (base, disabled, active)] == ["base", "disabled_wrapper", "contingency"]
    with patch.object(agent, "vad_pts_bbox_to_hc_obs", wraps=agent.vad_pts_bbox_to_hc_obs) as convert:
        expected = _trace(base, 25)
        convert.assert_not_called()
        assert expected == _trace(disabled, 25)
        assert convert.call_count == 25
        assert expected == _trace(active, 25)
        assert convert.call_count == 50
    assert any(row[3] != 0.0.hex() for row in expected)
    assert all(row["phase"] == "BASE" for row in active.telemetry_steps)


def test_cone_counts_and_identical_controls_with_disabled_wrapper(start):
    base, disabled = [start(arm, perception_score_threshold=.8) for arm in ARMS[:2]]
    detections = _detections(
        [_box(0., 9.), _box(2., 2.), _box(0., -9.), _box(1., 8.), _box(0., 9.), _box(0., 9.)],
        [5, 5, 5, 5, 5, 4], np.array([.8, 1., .79, 1.01, np.nan, .95], np.float32))
    for instance, count in ((base, 0), (disabled, 2)):
        instance.vad_backend.detections = detections
        for i in range(12):
            instance.run_step(_frame(i, 5. + i / 2.), i / 20.)
        instance.destroy()
        data = json.loads(instance.telemetry_path.read_text())
        for i, row in enumerate(data["steps"]):
            assert row["n_traffic_cone_raw"] == count
            assert row["speed_mps"] == 5. + i / 2.
            assert row["contract_mapped"] is True
            assert row["trigger_activate"] is row["emergency_active"] is False
            assert 0. <= row["plan_ms"] <= row["step_ms"]
            assert 0. <= row["vad_infer_ms"] <= row["step_ms"]
        summary = data["summary"]
        assert summary["n_traffic_cone_raw"] == 12 * count
        assert summary["mean_speed_mps"] == 7.75
        assert summary["trigger_rate"] == summary["emergency_rate"] == 0.
        assert summary["unmapped_contract_steps"] == summary["override_steps"] == 0
        for key in ("mean_plan_ms", "p95_plan_ms", "mean_step_ms", "mean_vad_infer_ms"):
            assert np.isfinite(summary[key])
        assert summary["p95_plan_ms"] == max(r["plan_ms"] for r in data["steps"])
    for a, b in zip(base.telemetry_steps, disabled.telemetry_steps):
        assert len({agent.canonical_digest(r[k]) for r in (a, b) for k in ("u_base", "u_applied")}) == 1
        assert b["n_front"] == b["n_side"] == b["n_rear"] == 0


@pytest.mark.parametrize("field,extra", [
    ("SPEED", dict(speed=7., metric_info={})), ("CAM_FRONT", [{"actors": []}]),
    ("GPS", np.array([1., 2.], dtype=np.dtype("f8", metadata={"world": []}))),
    ("IMU", np.array([{}] * 7, dtype=object)),
])
def test_nested_non_sensor_data_rejected_before_inference(start, field, extra):
    instance = start("VAD_DISABLED")
    data = _frame()
    data[field] = (0, extra)
    with pytest.raises(ValueError):
        instance.run_step(data, .05)
    assert instance.vad_backend.features == []
    assert instance.adapter.last_receipt is None


@pytest.mark.parametrize("field", ["ego_fut_preds", "local_command_xy", "command_near",
                                   "boxes_3d", "map_pts_3d"])
def test_nested_model_metadata_rejected_before_consumers(start, field):
    instance = start("VAD_DISABLED")
    backend = instance.vad_backend
    output = backend.infer(agent._sensor_readings(_frame()), 0, 0.)
    backend.features.clear()
    destination = output if field in output else output["pts_bbox"]
    destination[field] = {"ground_truth": []}
    backend.infer = Mock(return_value=output)
    with patch.object(agent, "validate_vad_observation", wraps=agent.validate_vad_observation) as validate, \
            patch.object(agent, "vad_pts_bbox_to_hc_obs") as convert, pytest.raises(ValueError):
        instance.run_step(_frame(), .05)
    if field in output:
        validate.assert_not_called()
    convert.assert_not_called()
    assert instance.adapter.last_receipt is None


def test_no_metric_collection_without_logging_and_nan_compass(start, monkeypatch):
    instance = start("VAD", telemetry_dir=None)
    monkeypatch.setattr(agent, "carla", SimpleNamespace(VehicleControl=SimpleNamespace))
    frame = _frame()
    frame["IMU"] = (0, np.array([1.] * 6 + [np.nan]))
    frame["SPEED"] = (0, {"speed": -0.002})
    with patch.object(instance.vad_backend, "infer", wraps=instance.vad_backend.infer) as infer:
        control = instance.run_step(frame, .05)
        np.testing.assert_array_equal(infer.call_args.args[0]["IMU"], np.zeros(7))
        assert infer.call_args.args[0]["SPEED"] == 0.0
    assert vars(control) == asdict(instance.adapter.last_receipt.u_applied)
    instance.get_metric_info.assert_not_called()


def test_single_feedback_and_emergency_steer_fifo(start):
    instance = start("VAD_B0_emg")
    worker, adapter = instance.worker, instance.adapter
    process = worker.process
    events = []
    submit, apply = worker.request, adapter.apply_feedback

    def rpc(msg):
        events.append(msg["cmd"])
        if msg["cmd"] == "feedback":
            assert msg == dict(cmd="feedback", applied=asdict(adapter.last_receipt.u_applied))
        return submit(msg)

    def feedback(*args, **kwargs):
        events.append("adapter")
        return apply(*args, **kwargs)

    def metrics():
        events.append("metrics")
        return {"diagnostic": len(events)}

    instance.get_metric_info.side_effect = metrics
    with patch.object(worker, "request", side_effect=rpc), patch.object(adapter, "apply_feedback",
                                                                       side_effect=feedback) as calls:
        commands = []
        for i in range(14):
            # Tick 1 blocks the VAD right steer. Tick 2 permits it during braking.
            boxes = [_box(0., 6.4), _box(2. if i == 1 else -2., 1.)]
            instance.vad_backend.detections = _detections(boxes, [0, 3]) if i in (1, 2) else _detections()
            commands.append(instance.run_step(_frame(i), i / 20.))
            assert events == ["step", "adapter", "feedback", "metrics"] * (i + 1)
            assert adapter.prev_control_cache == commands[-10:]
            assert calls.call_args.kwargs["used_proposed"] == (i not in (1, 2))
            assert calls.call_args.kwargs["u_selected"] == commands[-1]
            if i in (1, 2):
                assert adapter.last_receipt.arbitration_reason == "visible_emergency"
                assert adapter.last_receipt.u_base.steer > 0.
                assert commands[-1].brake == 1. and commands[-1].throttle == 0.
        assert commands[1].steer == 0. < commands[2].steer
        assert instance.vad_backend.features == [0.] * 10 + [c.steer for c in commands[:4]]
    instance.destroy()
    assert process.poll() == 0 and instance.worker is None


@pytest.mark.parametrize("label,length", [(0, 4.), (7, .6)])
def test_real_b0_imminent_emergency_and_coverage(start, label, length):
    instance = start("VAD_B0_emg")
    assert instance.worker_ack["arm"] == "B0_emg"
    assert instance.worker_ack["native_backend"]["backend_id"] == "c99_lattice_v1"
    instance.vad_backend.detections = _detections(
        [_box(0., 4.4 + length / 2., length), _box(2., 1.), _box(-1., -19., vy=5.)], [label, 3, 0])
    command = instance.run_step(_frame(), .05)
    receipt = instance.adapter.last_receipt
    assert receipt.u_base.throttle > 0. and receipt.u_base.brake == 0.
    assert command == Command(0., 0., 1.) == receipt.u_selected == receipt.u_applied
    assert receipt.arbitration_reason == "visible_emergency"
    instance.destroy()
    data = json.loads(instance.telemetry_path.read_text())
    row, = data["steps"]
    assert (row["n_front"], row["n_side"], row["n_rear"], row["n_occluder"]) == (1, 1, 1, 0)
    assert not row["map_geometry_valid"]
    assert data["summary"]["override_steps"] == data["summary"]["emergency_steps"] == 1
    assert row["emergency_active"] is True and data["summary"]["emergency_rate"] == 1.
    assert data["summary"]["preventive_override_steps"] == 0
    assert data["perception_adapter_digest"] == agent.perception_adapter_digest()
    metrics = instance.telemetry_path.parent / instance.save_name / "metric_info.json"
    assert json.loads(metrics.read_text()) == {"0": {}}


@pytest.mark.parametrize("with_lane", [False, True])
def test_real_v5_parked_van_selects_and_executes_preventive_contract(start, with_lane):
    instance = start("VAD_V5_full")
    assert instance.worker_ack["arm"] == "HEGEL_TREE"
    assert instance.worker_ack["authority_mode"] == "CALIBRATED_GUARD"
    backend = instance.vad_backend
    backend.displacement = [0., 6.75]
    lane = _lane() if with_lane else {}
    reference = VadContingencyAdapter()
    for i in range(31):
        # Establish the frozen monitor's consecutive clear history, then observe
        # three successive high-confidence views of the same stationary van.
        if i < 28:
            backend.detections = _detections(**lane)
        else:
            gap = 29. - .65 * (i - 28)
            backend.detections = _detections([_box(2.6, gap + 2.4 + 2.5, 5.)], [1], **lane)
        applied = instance.run_step(_frame(i, 13.), 9. + i / 20.)
        row = instance.telemetry_steps[-1]
        assert row["n_occluder"] == int(i >= 28)
        assert row["map_geometry_valid"] is with_lane
        contract = None
        if i == 30:
            assert row["phase"] == "PREPARING" and row["selected_contract_id"] == "dv3/y0/early"
            contract = agent.PreventiveContract("dv3/y0/early", 3., 0., .6)
            assert row["arbitration_reason"] == "preventive_contract:dv3/y0/early"
            assert row["u_base"]["throttle"] == .75 and applied.brake == 1.
        else:
            assert row["arbitration_reason"] == "base" and applied.throttle == .75
        obs = dict(timestamp_ns=i * 50000000, SPEED=13., command_near=4, local_command_xy=[4., 12.],
                   ego_fut_preds=np.tile(backend.displacement, (6, 6, 1)).astype(np.float32))
        expected = reference.propose(obs, contract)
        assert applied == expected
        receipt = reference.apply_feedback(expected, arbitration_reason=row["arbitration_reason"])
        assert instance.adapter.last_receipt == receipt
        assert instance.adapter.controller_memory_digest == reference.controller_memory_digest
    instance.destroy()
    summary = json.loads(instance.telemetry_path.read_text())["summary"]
    assert summary["n_occluder"] == 3 and summary["preventive_steps"] == summary["override_steps"] == 1
    assert summary["emergency_steps"] == 0 and summary["map_geometry_valid_steps"] == 31 * with_lane


@pytest.mark.parametrize("phase,contract,emergency,clear,reason", [
    ("COMMITTED", "dv1/y0.25/full", False, True, "preventive_contract:dv1/y0.25/full"),
    ("PREPARING", "base", False, True, "base"),
    ("PREPARING", "unknown", False, True, "base"),
    ("RECOVERING", "dv3/y0/early", False, True, "base"),
    ("RECOVERING", "unknown", False, True, "base"),
    ("COMMITTED", "unknown", True, True, "visible_emergency"),
    ("COMMITTED", "dv3/y0/early", True, True, "visible_emergency"),
    ("PREPARING", "dv3/y0/early", True, False, "visible_emergency"),
])
def test_offer_priority_and_explicit_side_clear(phase, contract, emergency, clear, reason):
    obs = dict(timestamp_ns=0, SPEED=7., command_near=4, local_command_xy=[4., 12.],
               ego_fut_preds=np.tile([.25, 3.75], (6, 6, 1)))
    offer = dict(u_selected=dict(throttle=.01, brake=0.), selected_contract_id=contract,
                 arbitration_reason="visible_emergency" if emergency else "base", phase=phase, side_clear=clear)
    adapter = VadContingencyAdapter()
    audit = {}
    receipt = agent._arbitrate(adapter, obs, {}, offer, audit=audit)
    fallback = not emergency and phase in ("PREPARING", "COMMITTED") and reason == "base"
    assert audit["contract_mapped"] is (not fallback)
    assert receipt.arbitration_reason == reason and receipt.u_selected == receipt.u_applied
    assert len(adapter.prev_control_cache) == 1
    if emergency:
        assert receipt.u_applied == Command(0., receipt.u_base.steer if clear else 0., 1.)
        assert receipt.u_proposed == receipt.u_base
    elif reason == "base":
        assert receipt.u_applied == receipt.u_base
    else:
        assert receipt.u_applied == receipt.u_proposed != receipt.u_base


@pytest.mark.parametrize("phase,contract_id,mapped", [
    ("PREPARING", "dv4.5/y0/yield", True),
    ("COMMITTED", "dv8/y-0.4/yield", True),
    ("COMMITTED", "dv9/y0/yield", False),
])
def test_yield_execution_or_explicit_fallback(start, phase, contract_id, mapped):
    worker = Mock()
    offer = dict(u_selected=dict(throttle=.25, brake=0.), selected_contract_id=contract_id,
                 phase=phase, trigger_activate=True)
    worker.request.side_effect = [offer, dict(ok=True)]
    with patch.object(agent, "_start_worker", return_value=(worker, {})):
        instance = start("VAD_V5_full")
    control = instance.run_step(_frame(), 0.)
    assert worker.request.call_args.args == (dict(cmd="feedback", applied=asdict(control)),)
    instance.destroy()
    data = json.loads(instance.telemetry_path.read_text())
    row, = data["steps"]
    assert row["selected_contract_id"] == contract_id and row["contract_mapped"] is mapped
    assert row["trigger_activate"] is True and row["overlay_override"] is mapped
    assert row["u_applied"] == asdict(control)
    if mapped:
        assert row["arbitration_reason"] == "preventive_contract:" + contract_id
        assert row["u_base"]["throttle"] > 0. and control.brake == 1.
    else:
        assert row["arbitration_reason"] == "base" and row["u_applied"] == row["u_base"]
    summary = data["summary"]
    assert summary["trigger_activate_steps"] == summary["trigger_rate"] == 1
    assert summary["unmapped_contract_steps"] == int(not mapped)
    assert summary["preventive_steps"] == summary["preventive_override_steps"] == int(mapped)


def test_timing_includes_feedback_and_diagnostics_but_excludes_flush(start, monkeypatch):
    worker = Mock()
    with patch.object(agent, "_start_worker", return_value=(worker, {})):
        instance = start("VAD_V5_full")
    clock = Mock(return_value=0.)
    monkeypatch.setattr(agent, "time", SimpleNamespace(perf_counter=clock))

    def timed(seconds, fn):
        def call(*args, **kwargs):
            clock.return_value += seconds
            return fn(*args, **kwargs)
        return call

    offer = dict(u_selected=dict(throttle=.25, brake=0.), phase="BASE")
    worker.request.side_effect = timed(.003, lambda msg: offer if msg["cmd"] == "step" else dict(ok=True))
    backend = instance.vad_backend
    monkeypatch.setattr(backend, "infer", timed(.010, backend.infer))
    monkeypatch.setattr(agent, "vad_pts_bbox_to_hc_obs", timed(.002, agent.vad_pts_bbox_to_hc_obs))
    monkeypatch.setattr(agent, "_arbitrate", timed(.001, agent._arbitrate))
    instance.get_metric_info.side_effect = timed(.004, dict)
    monkeypatch.setattr(instance, "_flush", timed(1., instance._flush))
    instance.run_step(_frame(), 0.)
    summary = json.loads(instance.telemetry_path.read_text())["summary"]
    assert summary["mean_vad_infer_ms"] == pytest.approx(10.)
    assert summary["mean_plan_ms"] == pytest.approx(9.)
    assert summary["mean_step_ms"] == pytest.approx(23.)


def test_configured_threshold_and_model_output_whitelist(start, monkeypatch):
    instance = start("VAD_DISABLED", perception_score_threshold=.8)
    instance.vad_backend.detections = _detections([_box(0., 10.)], [0], [.7], **_lane(),
                                                **{k: object() for k in EXTRAS})
    infer = instance.vad_backend.infer

    def inject(*args):
        return dict(infer(*args), **{k: object() for k in EXTRAS})

    monkeypatch.setattr(instance.vad_backend, "infer", inject)
    with patch.object(agent, "validate_vad_observation", wraps=agent.validate_vad_observation) as validate:
        instance.run_step(_frame(), .05)
        assert set(validate.call_args.args[0]) == set(SENSORS).union(
            {"command_near", "timestamp_ns", "local_command_xy", "ego_fut_preds"})
    instance.destroy()
    data = json.loads(instance.telemetry_path.read_text())
    assert data["perception_adapter_digest"] == agent.perception_adapter_digest(.8)
    assert data["steps"][0]["n_front"] == 0 and data["steps"][0]["map_geometry_valid"]


@pytest.mark.parametrize("arm,changes", [
    ("invalid", {}), ("VAD", dict(perception_score_threshold=1.1)),
    ("VAD_B0_emg", dict(worker_python="")), ("VAD_B0_emg", dict(require_native_backend=1)),
    ("VAD_V5_full", dict(leaf_support_json=None)), ("VAD_V5_full", dict(tree_json=__file__)),
])
def test_config_and_artifact_pins_fail_before_spawn(tmp_path, arm, changes):
    instance = object.__new__(agent.HegelB2DVadAgent)
    with patch.object(agent, "WorkerProcessClient") as spawn, pytest.raises(ValueError):
        instance.setup(_config(tmp_path, arm, **changes), vad_backend=Replay())
    spawn.assert_not_called()


def test_failed_reset_closes_worker_and_restores_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("HC_LATTICE_BACKEND", "auto")
    monkeypatch.delenv("HC_REQUIRE_NATIVE_BACKEND", raising=False)
    worker = Mock()
    worker.request.return_value = dict(ok=True, schema="hc-ipc/1", arm="B0_emg", settings_digest="bad")
    with patch.object(agent, "WorkerProcessClient", return_value=worker) as spawn, pytest.raises(ValueError):
        instance = object.__new__(agent.HegelB2DVadAgent)
        instance.setup(_config(tmp_path, "VAD_B0_emg"), vad_backend=Replay())
    assert spawn.call_args.args[1] == ROOT / "src/hegel_contingency/contingency_arms.py"
    assert os.environ["HC_LATTICE_BACKEND"] == "auto" and "HC_REQUIRE_NATIVE_BACKEND" not in os.environ
    worker.close.assert_called_once_with()


def test_zoo_backend_preprocessing_and_inference(monkeypatch, tmp_path):
    from contextlib import nullcontext
    from hashlib import sha256

    def module(name, **attrs):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attrs))

    def tensor(value):
        return SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: value))

    monkeypatch.setattr(sys, "path", sys.path.copy())
    cfg = SimpleNamespace(model=SimpleNamespace(pretrained="missing.pth"), get={}.get,
                          inference_only_pipeline=[dict(type=t) for t in (
                              "LoadMultiViewImageFromFilesInCeph", "LoadMultiViewImageFromFiles", "Keep")])
    arrays = dict(boxes_3d=np.arange(9)[None, :], scores_3d=np.array([.9]), labels_3d=np.array([1]),
                  map_pts_3d=np.zeros((1, 20, 2)), map_scores_3d=np.array([.7]), map_labels_3d=np.array([2]))
    raw = {k: tensor(v) for k, v in arrays.items()}
    raw["boxes_3d"] = SimpleNamespace(tensor=raw["boxes_3d"])
    predictions = np.ones((6, 6, 2), np.float32)
    raw.update(ego_fut_preds=tensor(predictions), metric_info=object())
    model = Mock(return_value=[dict(pts_bbox=raw)])
    checkpoint, pipeline, image = Mock(), Mock(), Mock()
    compose = Mock(return_value=pipeline)
    batch = dict(img=[image], img_metas=[Mock()])

    def build(model_cfg, **kwargs):
        assert model_cfg.pretrained is None
        return model

    def solve(equations, initial):
        np.testing.assert_allclose(equations(initial), (0., 0.))
        return initial

    def encode(ext, rgb, params):
        assert ext == ".jpg" and params == [7, 20]
        return True, rgb

    def decode(encoded, flag):
        assert flag == 2
        return encoded + 1

    class Rotation(list):
        rotation_matrix = np.eye(3)

    quaternion = Mock(return_value=Rotation([1., 0., 0., 0.]))
    planner = Mock()
    planner.gps_to_location.return_value = np.array([3., -5.])
    planner.run_step.return_value = (np.array([13., -3.]), SimpleNamespace(value=2))
    factory = Mock(return_value=planner)
    module("Bench2DriveZoo.team_code.planner", RoutePlanner=factory)
    module("scipy.optimize", fsolve=solve)
    module("pyquaternion", Quaternion=quaternion)
    module("torch", device=str, no_grad=nullcontext, is_tensor=lambda x: True, cuda=Mock())
    module("cv2", IMWRITE_JPEG_QUALITY=7, IMREAD_COLOR=2, COLOR_BGR2RGB=1,
           cvtColor=lambda bgr, flag: bgr[..., ::-1], imencode=encode, imdecode=decode)
    module("bench2driveMMCV", Config=SimpleNamespace(fromfile=lambda path: cfg))
    module("bench2driveMMCV.models", build_model=build)
    module("bench2driveMMCV.utils", load_checkpoint=checkpoint)
    module("bench2driveMMCV.datasets.pipelines", Compose=compose)
    module("bench2driveMMCV.core.bbox", get_box_type=lambda name: (name, None))
    module("bench2driveMMCV.parallel.collate", collate=Mock(return_value=batch))

    backend = agent._ZooBackend(dict(bench2drive_zoo_root=str(tmp_path / "Bench2DriveZoo"),
                                     vad_config_path="vad.py", vad_ckpt_path="vad.pth"))
    checkpoint.assert_called_once_with(model, "vad.pth", map_location="cpu", strict=True)
    model.to.assert_called_once_with("cuda:0")
    model.eval.assert_called_once_with()
    compose.assert_called_once_with([dict(type="Keep")])
    plan = [(dict(lat=0., lon=0.), 4)]
    backend.set_route(plan, SimpleNamespace(x=0., y=0.))
    factory.assert_called_once_with(4., 50., lat_ref=0., lon_ref=0.)
    planner.set_route.assert_called_once_with(plan, True)
    cameras = ("FRONT", "FRONT_LEFT", "FRONT_RIGHT", "BACK", "BACK_LEFT", "BACK_RIGHT")
    sensors = {"CAM_" + name: np.array([[[i, 20, 40, 255]]], np.uint8) for i, name in enumerate(cameras)}
    sensors.update(IMU=np.array([1, 2, 3, 4, 5, 6, np.pi / 2]), GPS=np.array([7., 8., 9.]), SPEED=6.)
    result = backend.infer(sensors, 0, -.25)
    np.testing.assert_array_equal(planner.gps_to_location.call_args.args[0], [7., 8.])
    quaternion.assert_called_once_with(axis=[0, 0, 1], radians=0.)
    frame = pipeline.call_args.args[0]
    assert frame["img_shape"] == frame["ori_shape"] == frame["pad_shape"] == (1, 1, 3, 6)
    np.testing.assert_array_equal(np.array(frame["img"])[:, 0, 0], [[41, 21, i + 1] for i in range(6)])
    np.testing.assert_array_equal(frame["can_bus"], [3, 5, 0, 1, 0, 0, 0, 6, 0, 0, 1, -2, 3, -4, -5, -6, 0, 0])
    np.testing.assert_allclose(frame["ego_lcf_feat"], [3, 5, 1, -2, 0, 4.89238167, 1.83671331, np.hypot(3, 5), -.25])
    np.testing.assert_array_equal(frame["ego_fut_cmd"], [0, 1, 0, 0, 0, 0])
    np.testing.assert_allclose(frame["l2g_t"], [2.61, 5, 1.84])
    np.testing.assert_array_equal(frame["l2g_r_mat"], [[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    # Independent hashes of the six matrices from Zoo d9caa0af in inference order.
    for key, expected in (("lidar2img", "7c10a0bf3e31e4a68388ee0d7363ff3b72b2e00a49986ee084ffec29d9b92a1a"),
                          ("lidar2cam", "27fc39ade0864af2787cbea0323c30c65b44d23575dff4b35abb8075e43ae8b9")):
        assert sha256(frame[key].astype("<f8").tobytes()).hexdigest() == expected
    image.to.assert_called_once_with("cuda:0")
    batch["img_metas"][0].to.assert_not_called()
    model.assert_called_once_with(batch, return_loss=False, rescale=True)
    assert frame["command"] == 1 and result["command_near"] == 2
    np.testing.assert_allclose(result["local_command_xy"], [2, 10])
    np.testing.assert_array_equal(result["ego_fut_preds"], predictions)
    assert result["pts_bbox"].keys() == arrays.keys()
    for key, array in arrays.items():
        np.testing.assert_array_equal(result["pts_bbox"][key], array)
    backend.close()
