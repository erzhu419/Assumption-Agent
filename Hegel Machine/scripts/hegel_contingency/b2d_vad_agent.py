"""Sensor-only Track N agent for the Python 3.8 Bench2Drive evaluator.

Set vad_backend before setup to replay offline. Its infer(sensors, timestamp_ns,
ego_lcf_feat_8) receives unwrapped numeric readings and returns command_near,
local_command_xy, ego_fut_preds and pts_bbox. PID and history belong exclusively
to VadContingencyAdapter. The separate policy process receives only hc-ipc/1.
"""
from dataclasses import asdict
from hashlib import sha256
import importlib
import json
import math
from numbers import Integral
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

SRC = Path(__file__).resolve().parents[2] / "src"
sys.path.insert(0, str(SRC))
from hegel_contingency.canonical import canonical_digest
from hegel_contingency.ipc_protocol import (
    SCHEMA_VERSION, WorkerProcessClient, decode_msg, make_step, validate_step, worker_environment,
)
from hegel_contingency.track_n_vad import (
    Command, PreventiveContract, VadContingencyAdapter, select_vad_command_index,
    vad_xy_to_carla_local, validate_vad_observation,
)

try:
    import carla
except ImportError:
    carla = None

try:
    from leaderboard.autoagents.autonomous_agent import AutonomousAgent, Track
except ImportError:
    Track = SimpleNamespace(SENSORS="SENSORS")

    class AutonomousAgent:
        def get_metric_info(self):
            return {}


def get_entry_point():
    return "HegelB2DVadAgent"


# Inference order and extrinsics from Bench2DriveZoo d9caa0af, team_code/vad_b2d_agent.py.
_CAMERAS = (
    ("CAM_FRONT", .80, 0., 0., 70),
    ("CAM_FRONT_LEFT", .27, -.55, -55., 70),
    ("CAM_FRONT_RIGHT", .27, .55, 55., 70),
    ("CAM_BACK", -2., 0., 180., 110),
    ("CAM_BACK_LEFT", -.32, -.55, -110., 70),
    ("CAM_BACK_RIGHT", -.32, .55, 110., 70),
)
_SENSOR_IDS = tuple(cam[0] for cam in _CAMERAS) + ("IMU", "GPS", "SPEED")
_BOX_FIELDS = ("boxes_3d", "scores_3d", "labels_3d")
_MAP_FIELDS = ("map_pts_3d", "map_scores_3d", "map_labels_3d")
_TICK_NS = 50000000


def _numeric(value):
    data = np.asarray(value)
    if data.dtype.kind not in "iuf" or data.dtype.metadata:
        raise ValueError("expected plain numeric data")
    return data


def _sensor_readings(input_data):
    # Rebuild from the closed list before even the injected backend sees a frame.
    readings = {}
    for name in _SENSOR_IDS:
        value = input_data[name]
        if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], Integral):
            value = value[1]
        if name == "SPEED":
            if isinstance(value, dict):
                if set(value) != {"speed"}:
                    raise ValueError("unexpected speedometer fields")
                value = value["speed"]
            speed = _numeric(value)
            if speed.shape or not np.isfinite(speed):
                raise ValueError("invalid speed")
            # CARLA SpeedometerReader returns signed dot(vel, forward); brake rebound can be -1e-4.
            readings[name] = max(0.0, float(speed))
        else:
            readings[name] = _numeric(value)
    if readings["IMU"].shape != (7,) or readings["GPS"].shape not in ((2,), (3,)):
        raise ValueError("invalid IMU or GPS")
    if np.isnan(readings["IMU"][-1]):
        readings["IMU"] = np.zeros(7)
    return readings


PERCEPTION_ADAPTER_VERSION = "vad-pts-bbox-sensor-only/2"
PERCEPTION_ADAPTER_SPEC = dict(
    version=PERCEPTION_ADAPTER_VERSION, perception_score_threshold=.35,
    coordinates="right,forward,width[3],length[4],vx[7],vy[8]",
    classes=("vehicle", "vehicle", "vehicle", "cyclist", None, None, None, "pedestrian", None),
    ego_half_length_m=2.40, ego_half_width_m=1., speed_limit_mps=50. / 3.6,
    front_lateral_m=6.5, rear_lateral_m=2.2, max_gap_m=30.,
    side_forward_m=(-4.5, 6.), side_lateral_m=(1.2, 5.5),
    occluder_labels=(1, 2), large_car_length_m=4.8, parked_mps=.5, edge_lateral_m=1.2,
    lane_labels=(0, 1, 2), lane_width_range_m=(2.5, 5.), default_lane_width_m=3.5,
    min_line_span_m=2., max_line_distance_m=5., max_line_slope=.5,
    lane_fit="require labels and scores, nearest longitudinal segment per marking, closest bracketing pair",
    route="cumulative waypoints, command fallback, curvature from first three points",
)
_DEFAULT_SCORE = PERCEPTION_ADAPTER_SPEC["perception_score_threshold"]


def _threshold(value):
    if type(value) not in (float, int) or not 0. <= value <= 1.:
        raise ValueError("expected a perception score threshold in [0, 1]")
    return float(value)


def perception_adapter_digest(perception_score_threshold=_DEFAULT_SCORE):
    return canonical_digest(dict(PERCEPTION_ADAPTER_SPEC,
                                 perception_score_threshold=_threshold(perception_score_threshold)))


def _lane_geometry(points, scores, labels, threshold):
    """Estimate lane coordinates at the ego axle from metric VAD polylines."""
    spec = PERCEPTION_ADAPTER_SPEC
    width = spec["default_lane_width_m"]
    fallback = (width, 0., 0., False)
    if points is None or scores is None or labels is None:
        return fallback
    points, scores, labels = map(_numeric, (points, scores, labels))
    if (points.ndim != 3 or points.shape[2] < 2 or scores.shape != (len(points),)
            or labels.shape != scores.shape):
        raise ValueError("invalid map geometry")
    lines = []
    for pts, keep, label in zip(points, (scores >= threshold) & (scores <= 1.), labels):
        if not keep or label not in spec["lane_labels"]:
            continue
        xy = pts[:, :2].astype(float)
        if len(xy) < 2 or not np.isfinite(xy).all() or np.ptp(xy[:, 1]) < spec["min_line_span_m"]:
            continue
        # Extrapolate a short distance at most. Transverse paint cannot bound a lane.
        segments = []
        for (x, y), (x1, y1) in zip(xy, xy[1:]):
            if y == y1:
                continue
            slope = (x1 - x) / (y1 - y)
            distance = max(0., min(y, y1), -max(y, y1))
            if distance <= spec["max_line_distance_m"] and abs(slope) <= spec["max_line_slope"]:
                segments.append((distance, x - slope * y, slope))
        if segments:
            lines.append(min(segments)[1:])
    left = max((line for line in lines if line[0] < 0.), default=None)
    right = min((line for line in lines if line[0] > 0.), default=None)
    if left is None or right is None:
        return fallback
    heading = -math.atan((left[1] + right[1]) * .5)
    width = float((right[0] - left[0]) * math.cos(heading))
    low, high = spec["lane_width_range_m"]
    if not low <= width <= high:
        return fallback
    offset = float(-.5 * (left[0] + right[0]) * math.cos(heading))
    return width, offset, heading, True


def _route(selected_traj_vad, local_command_xy):
    points = vad_xy_to_carla_local(selected_traj_vad).astype(float)
    target = vad_xy_to_carla_local(local_command_xy)
    if points.shape != (6, 2) or target.shape != (2,):
        raise ValueError("invalid VAD route")
    route = points[points[:, 0] > 0.].tolist() or [target.tolist()]
    curvature = 0.
    if len(route) >= 3:
        a, b = np.diff(route[:3], axis=0)
        length = .5 * (math.hypot(*a) + math.hypot(*b))
        if length > 0.:
            curvature = math.atan2(a[0] * b[1] - a[1] * b[0], a @ b) / length
    return route, curvature


def vad_pts_bbox_to_hc_obs(timestamp_ns, speed_mps, accel_mps2, yaw_rad, local_command_xy,
                           selected_traj_vad, boxes_3d, scores_3d, labels_3d, map_pts_3d=None,
                           map_scores_3d=None, map_labels_3d=None, *, score_threshold=_DEFAULT_SCORE):
    """Pure VAD to hc-ipc/1 conversion. Side and longitudinal windows may overlap."""
    spec = PERCEPTION_ADAPTER_SPEC
    threshold = _threshold(score_threshold)
    boxes, scores, labels = map(_numeric, (boxes_3d, scores_3d, labels_3d))
    if (boxes.ndim != 2 or boxes.shape[1] < 7 or scores.shape != (len(boxes),)
            or labels.shape != scores.shape or labels.dtype.kind not in "iu"):
        raise ValueError("invalid VAD detection tensors")
    half = spec["ego_half_length_m"]
    front, side, rear, cues = [], [], [], []
    side_min, side_max = spec["side_forward_m"]
    inner, outer = spec["side_lateral_m"]
    # Compare in the model's score dtype so a float32 threshold is inclusive.
    for i in np.flatnonzero((scores >= threshold) & (scores <= 1.)):
        box, score, label = boxes[i], scores[i], labels[i]
        if not 0 <= label < len(spec["classes"]):
            continue
        kind = spec["classes"][label]
        if not kind or not np.isfinite(box[:9]).all() or box[4] <= 0:
            continue
        lateral, forward, length = float(box[0]), float(box[1]), float(box[4])
        speed = math.hypot(*box[7:9]) if len(box) >= 9 else 0.
        gap = abs(forward) - (half + .5 * length)
        distance = abs(lateral)
        large = label in spec["occluder_labels"] or (label == 0 and length >= spec["large_car_length_m"])
        if large and speed <= spec["parked_mps"] and distance >= spec["edge_lateral_m"]:
            kind = "occluder"
        track = dict(kind=kind, gap_m=max(0., gap), lateral_m=lateral, speed_mps=speed)
        if side_min <= forward <= side_max and inner < distance <= outer:
            side.append(track)
        if not 0. < gap <= spec["max_gap_m"]:
            continue
        if forward > 0. and distance <= spec["front_lateral_m"]:
            front.append(track)
            if kind == "occluder":
                cues.append(dict(kind=kind, score=float(score)))
        if forward < -half and distance <= spec["rear_lateral_m"]:
            rear.append(track)

    width, offset, heading, valid = _lane_geometry(map_pts_3d, map_scores_3d, map_labels_3d, threshold)
    route, bend = _route(selected_traj_vad, local_command_xy)
    # The verifier uses lane-centred bounds and tracks the ego offset separately.
    ego = dict(speed_mps=float(speed_mps), accel_mps2=float(accel_mps2), yaw_rad=float(yaw_rad),
               lateral_offset_m=offset, speed_limit_mps=spec["speed_limit_mps"], curvature_inv_m=bend,
               red_light_stop_dist_m=None, lane_width_m=width, left_boundary_m=-width / 2.,
               right_boundary_m=width / 2., relative_heading_rad=heading, ego_half_length_m=half,
               ego_half_width_m=spec["ego_half_width_m"], ego_box_offset_x_m=0., ego_box_offset_y_m=0.,
               ego_box_yaw_rad=0., geometry_source="perception", geometry_valid=valid)
    step = make_step(timestamp_ns, ego, front, rear, side, route, cues)
    validate_step(step)
    return step


# Preserve the published decimal calibration, including the small nonzero entries.
_LIDAR2IMG = np.array([
    [[1142.51841, 800, 0, -952],
     [0, 450, -1142.51841, -809.704417],
     [0, 1, 0, -1.19], [0, 0, 0, 1]],
    [[6.03961325e-14, 1394.75744, 0, -920.539908],
     [-368.61842, 258.109396, -1142.51841, -647.29675],
     [-0.819152044, 0.573576436, 0, -0.829094072], [0, 0, 0, 1]],
    [[1310.64327, -477.035138, 0, -406.010608],
     [368.61842, 258.109396, -1142.51841, -647.29675],
     [0.819152044, 0.573576436, 0, -0.829094072], [0, 0, 0, 1]],
    [[-560.166031, -800, 0, -1288],
     [5.5109106e-14, -450, -560.166031, -858.939847],
     [1.2246468e-16, -1, 0, -1.61], [0, 0, 0, 1]],
    [[-1142.51841, 800, 0, -684.385123],
     [-422.861679, -153.909064, -1142.51841, -496.004706],
     [-0.939692621, -0.342020143, 0, -0.492889531], [0, 0, 0, 1]],
    [[360.989788, -1347.23223, 0, -104.238127],
     [422.861679, -153.909064, -1142.51841, -496.004706],
     [0.939692621, -0.342020143, 0, -0.492889531], [0, 0, 0, 1]],
], dtype=float)
_LIDAR2CAM = np.array([
    [[1, 0, 0, 0],
     [0, 0, -1, -0.24],
     [0, 1, 0, -1.19], [0, 0, 0, 1]],
    [[0.57357644, 0.81915204, 0, -0.22517331],
     [0, 0, -1, -0.24],
     [-0.81915204, 0.57357644, 0, -0.82909407], [0, 0, 0, 1]],
    [[0.57357644, -0.81915204, 0, 0.22517331],
     [0, 0, -1, -0.24],
     [0.81915204, 0.57357644, 0, -0.82909407], [0, 0, 0, 1]],
    [[-1, 0, 0, 0],
     [0, 0, -1, -0.24],
     [0, -1, 0, -1.61], [0, 0, 0, 1]],
    [[-0.34202014, 0.93969262, 0, -0.25388956],
     [0, 0, -1, -0.24],
     [-0.93969262, -0.34202014, 0, -0.49288953], [0, 0, 0, 1]],
    [[-0.34202014, -0.93969262, 0, 0.25388956],
     [0, 0, -1, -0.24],
     [0.93969262, -0.34202014, 0, -0.49288953], [0, 0, 0, 1]],
], dtype=float)
_LIDAR2EGO = np.array([[0., 1., 0., -.39], [-1., 0., 0., 0.], [0., 0., 1., 1.84], [0., 0., 0., 1.]])


def _route_reference(first_gps, origin):
    """Align the first supplied route waypoint with the Zoo Mercator projection."""
    from scipy.optimize import fsolve

    radius = 6378137.
    lat, lon = first_gps["lat"], first_gps["lon"]

    def equations(ref):
        x, y = ref
        scale = math.cos(x * math.pi / 180.)
        return (lon * scale - origin.x * 180. / (math.pi * radius) - scale * y,
                math.log(math.tan((lat + 90.) * math.pi / 360.)) * radius * scale + origin.y
                - scale * radius * math.log(math.tan((90. + x) * math.pi / 360.)))

    return fsolve(equations, [0, 0])


def _jpeg_images(sensors):
    import cv2

    images = []
    for name, *_ in _CAMERAS:
        rgb = cv2.cvtColor(sensors[name][:, :, :3], cv2.COLOR_BGR2RGB)
        ok, encoded = cv2.imencode(".jpg", rgb, [int(cv2.IMWRITE_JPEG_QUALITY), 20])
        if not ok:
            raise ValueError("JPEG encoding failed for " + name)
        images.append(cv2.imdecode(encoded, cv2.IMREAD_COLOR))
    return images


def _zoo_mmcv_prefix():
    try:
        importlib.import_module("bench2driveMMCV")
        return "bench2driveMMCV"
    except ImportError:
        return "mmcv"


class _ZooBackend:
    """Inference through the pinned Zoo model, stopping before its PID and logging."""

    def __init__(self, config):
        root = Path(config["bench2drive_zoo_root"]).resolve()
        sys.path[:0] = [str(p) for p in (root.parent, root) if str(p) not in sys.path]
        import torch
        prefix = _zoo_mmcv_prefix()
        self._mmcv_prefix = prefix
        Config = importlib.import_module(prefix).Config
        Compose = importlib.import_module(prefix + ".datasets.pipelines").Compose
        build_model = importlib.import_module(prefix + ".models").build_model
        load_checkpoint = importlib.import_module(prefix + ".utils").load_checkpoint

        self.device = config.get("device", "cuda:0")
        self.planner_type = importlib.import_module(root.name + ".team_code.planner").RoutePlanner
        self.planner = None
        self.frame = 0
        cfg = Config.fromfile(config["vad_config_path"])
        if cfg.get("plugin") and cfg.get("plugin_dir"):
            importlib.import_module(root.name + "." + cfg.plugin_dir.strip("/").replace("/", "."))
        cfg.model.pretrained = None
        self.model = build_model(cfg.model, train_cfg=cfg.get("train_cfg"), test_cfg=cfg.get("test_cfg"))
        load_checkpoint(self.model, config["vad_ckpt_path"], map_location="cpu", strict=True)
        self.model.to(torch.device(self.device))
        self.model.eval()
        loaders = ("LoadMultiViewImageFromFilesInCeph", "LoadMultiViewImageFromFiles")
        self.pipeline = Compose([p for p in cfg.inference_only_pipeline if p["type"] not in loaders])

    def set_route(self, plan, origin):
        lat, lon = _route_reference(plan[0][0], origin)
        self.planner = self.planner_type(4., 50., lat_ref=lat, lon_ref=lon)
        self.planner.set_route(plan, True)

    def infer(self, sensors, timestamp_ns, ego_lcf_feat_8):
        import torch
        get_box_type = importlib.import_module(self._mmcv_prefix + ".core.bbox").get_box_type
        collate = importlib.import_module(self._mmcv_prefix + ".parallel.collate").collate
        from pyquaternion import Quaternion

        images = _jpeg_images(sensors)
        pos = self.planner.gps_to_location(sensors["GPS"][:2])
        node, option = self.planner.run_step(pos)
        near = int(getattr(option, "value", option))
        index = select_vad_command_index(near)
        imu, speed = sensors["IMU"], sensors["SPEED"]
        compass = imu[-1]
        theta = -compass + np.pi / 2.
        rotation = Quaternion(axis=[0, 0, 1], radians=theta)
        rot_list = list(rotation)
        can_bus = np.zeros(18)
        can_bus[:2] = pos[0], -pos[1]
        can_bus[3:7] = rot_list
        can_bus[7] = speed
        can_bus[10:13] = imu[:3]
        can_bus[11] *= -1
        can_bus[13:16] = -imu[3:6]
        can_bus[16:18] = theta, theta / np.pi * 180.
        ego_lcf_feat = np.array([can_bus[0], can_bus[1], can_bus[10], can_bus[11], rot_list[-1],
                                 4.89238167, 1.83671331, math.hypot(can_bus[0], can_bus[1]), ego_lcf_feat_8])
        ego_fut_cmd = np.zeros(6)
        ego_fut_cmd[index] = 1.
        c, s = np.cos(compass), np.sin(compass)
        target = np.array([[c, -s], [s, c]]) @ (np.array([node[0], -node[1]]) - can_bus[:2])
        ego2world = np.eye(4)
        ego2world[:3, :3] = rotation.rotation_matrix
        ego2world[:2, 3] = can_bus[:2]
        lidar2global = ego2world @ _LIDAR2EGO
        shape = images[0].shape + (len(images),)
        results = dict(img=images, lidar2img=_LIDAR2IMG.copy(), lidar2cam=_LIDAR2CAM.copy(),
                       folder=" ", scene_token=" ", frame_idx=0, timestamp=self.frame / 20.,
                       box_type_3d=get_box_type("LiDAR")[0], can_bus=can_bus, ego_lcf_feat=ego_lcf_feat,
                       command=index, ego_fut_cmd=ego_fut_cmd, l2g_r_mat=lidar2global[:3, :3],
                       l2g_t=lidar2global[:3, 3], img_shape=shape, ori_shape=shape, pad_shape=shape)
        with torch.no_grad():
            batch = collate([self.pipeline(results)], samples_per_gpu=1)
            for key, data in batch.items():
                if key != "img_metas" and torch.is_tensor(data[0]):
                    data[0] = data[0].to(self.device)
            raw = self.model(batch, return_loss=False, rescale=True)[0]["pts_bbox"]
            detections = {}
            for key in _BOX_FIELDS + _MAP_FIELDS:
                if key in raw and raw[key] is not None:
                    tensor = raw[key].tensor if key == "boxes_3d" and hasattr(raw[key], "tensor") else raw[key]
                    detections[key] = tensor.cpu().numpy()
            predictions = raw["ego_fut_preds"].cpu().numpy()
        self.frame += 1
        return dict(command_near=near, local_command_xy=target, ego_fut_preds=predictions,
                    pts_bbox=detections)

    def close(self):
        import torch

        del self.model
        torch.cuda.empty_cache()


# Match lattice.GRID_V3 including the V1/V2 prefix. On Python 3.8 the frozen
# adapter provides its own compatible PreventiveContract class.
GRID_V3 = (PreventiveContract("base", 0., 0., 1.),) + tuple(
    PreventiveContract("dv{:g}/y{:g}/{}".format(dv, lateral, shape), dv, lateral, fraction)
    for reductions, shifts in (((.5, 1., 2., 3.), (-.4, 0., .4)),
                               ((0.,), (-.4, .4)),
                               ((0., .5, 1., 2., 3.), (-.25, -.15, .15, .25)))
    for dv in reductions for lateral in shifts
    for shape, fraction in (("early", .6), ("full", 1.))
)
# V5's additional full-duration contracts are outside the frozen lattice.
V5_YIELD_LEVELS = (4.5, 5.5, 6.5, 8.)
_YIELDS = tuple(
    PreventiveContract("dv{:g}/y{:g}/yield".format(dv, lateral), dv, lateral, 1.)
    for dv in V5_YIELD_LEVELS for lateral in (-.4, -.25, -.15, 0., .15, .25, .4)
)
_CONTRACTS = {c.contract_id: c for c in GRID_V3[1:] + _YIELDS}
WORKER_SCRIPT = SRC / "hegel_contingency" / "contingency_arms.py"
_NATIVE = "c99_lattice_v1"
# tree_promotion._frozen_workers_v43 pins for the Python 3.8 caller.
_SETTINGS = {
    "VAD_B0_emg": "b9cf65cf6a02f3008b335dbc7f17eda09413400dd4844aff24409f00c945de2c",
    "VAD_V5_full": "7b7b6444be54df0f0978dfe90c21ca03e789adb6d1f511ce99569bd6e13f03b9",
}
_TREE = "ad2924638c98ac4b4ef092151890b067e9fd5cf168dc0c9ffcfa947df0511fa8"
_SUPPORT = "d17812bfb5d26f6a9baee77d27a4a8a8282d537d4c85788f378f00977d30e25f"
_LEAF_DIGEST = "463f43d43921d0c52e4db496f1ead600f75ce19017fbd5e8aa70fa6856a532b1"


def _policy(config):
    policy = dict(ego_brake_mps2=6., ego_delay_s=.3, follower_brake_mps2=5., follower_delay_s=1.3,
                  follower_tail=True, conditional_recovery=True, monitor_version="predictive_v1",
                  rear_mode="candidate_conditioned", library_version="v3", lane_verifier_version="actual_v1")
    if config["arm"] == "VAD_B0_emg":
        return dict(policy, arm="B0_emg", clean_projection=False)
    for key, digest in (("tree_json", _TREE), ("leaf_support_json", _SUPPORT)):
        if not config.get(key) or sha256(Path(config[key]).read_bytes()).hexdigest() != digest:
            raise ValueError("expected frozen empty_v3_T1 " + key)
    return dict(policy, arm="HEGEL_TREE", action_consistent=True, clean_projection=True,
                require_full_history=True, wait_mode="masked_wait", tree_json_path=config["tree_json"],
                leaf_support_path=config["leaf_support_json"], enable_owned_revision=True,
                enable_protective_handoff=True, revision_cost=0., revision_yield_bank=True,
                enable_track_memory=True, enable_v5_hidden_physics=True, enable_v5_locus_latch=True,
                enable_v5_unified_initiation=True)


def _start_worker(config, episode_id):
    worker_python = config.get("worker_python")
    if not isinstance(worker_python, str) or not worker_python.strip():
        raise ValueError("contingency requires worker_python")
    require_native = config.get("require_native_backend", True)
    if type(require_native) is not bool:
        raise ValueError("require_native_backend must be boolean")
    policy = _policy(config)
    previous = worker_environment()
    overrides = dict(HC_LATTICE_BACKEND=_NATIVE if require_native else "auto",
                     HC_REQUIRE_NATIVE_BACKEND="1" if require_native else "0")
    os.environ.update(overrides)
    try:
        worker = WorkerProcessClient(worker_python, WORKER_SCRIPT)
    finally:
        for key in overrides:
            if key in previous:
                os.environ[key] = previous[key]
            else:
                os.environ.pop(key, None)
    try:
        ack = worker.request(dict(cmd="reset", episode_id=episode_id, mode="contingency", config=policy))
        if (ack.get("ok") is not True or ack.get("schema") != SCHEMA_VERSION
                or ack.get("arm") != policy["arm"] or ack.get("settings_digest") != _SETTINGS[config["arm"]]):
            raise ValueError("unexpected frozen worker settings")
        if require_native and (ack.get("native_backend") or {}).get("backend_id") != _NATIVE:
            raise ValueError("expected native lattice backend")
        if policy["arm"] == "HEGEL_TREE" and (
                ack.get("tree_sha256") != _TREE or ack.get("tree_file_sha256") != _TREE
                or ack.get("authority_mode") != "CALIBRATED_GUARD" or ack.get("leaf_support_digest") != _LEAF_DIGEST):
            raise ValueError("unexpected frozen tree or leaf support")
        return worker, ack
    except BaseException:
        worker.close()
        raise


def _arbitrate(adapter, vad_obs, step, offer, *, audit=None):
    # A mapping failure requires an active, non-emergency selection. Keep
    # this diagnostic outside both the worker message and the frozen receipt.
    if audit is not None:
        audit["contract_mapped"] = True
    if offer is None:
        applied = adapter.propose(vad_obs, None)
        return adapter.apply_feedback(applied)

    selected = offer["u_selected"]
    emergency = (offer.get("arbitration_reason") == "visible_emergency"
                 or (selected["brake"] >= .99 and selected["throttle"] == 0.))
    contract = None
    if not emergency and offer.get("phase") in ("PREPARING", "COMMITTED"):
        contract_id = offer.get("selected_contract_id")
        contract = _CONTRACTS.get(contract_id)
        if audit is not None and contract_id is not None and contract is None:
            audit["contract_mapped"] = False
    applied = adapter.propose(vad_obs, contract)
    reason = "base"
    if emergency:
        # The frozen server binds side_clear internally. When omitted on the
        # wire, use Track S's direction test with the actual VAD base steer.
        steer = applied.steer
        clear = offer.get("side_clear")
        if clear is None:
            clear = steer == 0. or all(steer * t["lateral_m"] < 0. for t in step["visible_side_tracks"])
        applied = Command(0., steer if clear else 0., 1.)
        reason = "visible_emergency"
    elif contract is not None:
        reason = "preventive_contract:" + contract.contract_id
    return adapter.apply_feedback(applied, u_selected=applied, arbitration_reason=reason,
                                  used_proposed=not emergency)


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    temporary.replace(path)


class HegelB2DVadAgent(AutonomousAgent):
    def sensors(self):
        sensors = [dict(type="sensor.camera.rgb", id=name, x=x, y=y, z=1.60,
                        roll=0., pitch=0., yaw=yaw, width=1600, height=900, fov=fov)
                   for name, x, y, yaw, fov in _CAMERAS]
        for name, kind, period in (("IMU", "imu", .05), ("GPS", "gnss", .01)):
            sensors.append(dict(type="sensor.other." + kind, id=name, x=-1.4, y=0., z=0.,
                                roll=0., pitch=0., yaw=0., sensor_tick=period))
        sensors.append(dict(type="sensor.speedometer", id="SPEED", reading_frequency=20))
        return sensors

    def setup(self, path_to_conf_file, *, vad_backend=None):
        self.track = Track.SENSORS
        self.worker = self.worker_ack = self.origin_time = None
        self.step = -1
        self.metric_info = {}
        self.telemetry_steps = []
        self.telemetry_path = None
        self.metric_paths = set()
        parts = str(path_to_conf_file).split("+")
        self.save_name = parts[-1] if len(parts) > 1 else time.strftime("%Y%m%d_%H%M%S")
        if not self.save_name or self.save_name in (".", "..") or Path(self.save_name).name != self.save_name:
            raise ValueError("invalid Bench2Drive save_name")
        config = decode_msg(Path(parts[0]).read_text(encoding="utf-8"))
        self.arm = config["arm"]
        modes = {"VAD": "base", "VAD_DISABLED": "disabled_wrapper"}
        if self.arm not in modes and self.arm not in _SETTINGS:
            raise ValueError("unknown B2D-N arm")
        self.adapter = VadContingencyAdapter(mode=modes.get(self.arm, "contingency"))
        self.threshold = _threshold(config.get("perception_score_threshold", _DEFAULT_SCORE))
        self.config_digest = canonical_digest(config)
        if config.get("telemetry_dir"):
            directory = Path(config["telemetry_dir"])
            self.telemetry_path = directory / (self.save_name + "_telemetry.json")
            self.metric_paths.add(directory / self.save_name / "metric_info.json")
        if os.environ.get("SAVE_PATH"):
            self.metric_paths.add(Path(os.environ["SAVE_PATH"]) / self.save_name / "metric_info.json")
        if vad_backend is None:
            vad_backend = getattr(self, "vad_backend", None)
        if vad_backend is None:
            for field in ("vad_config_path", "vad_ckpt_path", "bench2drive_zoo_root"):
                if not config.get(field):
                    raise ValueError("live VAD requires " + field)
            vad_backend = _ZooBackend(config)
        self.vad_backend = vad_backend
        if self.arm in _SETTINGS:
            self.worker, self.worker_ack = _start_worker(config, self.save_name)

    def run_step(self, input_data, timestamp):
        step_start = time.perf_counter()
        sensors = _sensor_readings(input_data)
        if isinstance(self.vad_backend, _ZooBackend) and self.vad_backend.planner is None:
            self.vad_backend.set_route(self._global_plan, self._global_plan_world_coord[0][0].location)
        if self.origin_time is None:
            self.origin_time = timestamp
        # Quantize GameTime once to maintain exact 20 Hz packet epochs.
        decision_ns = round((timestamp - self.origin_time) * 20) * _TICK_NS
        feature = self.adapter.ego_lcf_feat_8
        infer_start = time.perf_counter()
        result = self.vad_backend.infer(sensors, decision_ns, feature)
        plan_start = time.perf_counter()
        command = result["command_near"]
        select_vad_command_index(command)
        vad_obs = dict(sensors, timestamp_ns=decision_ns, command_near=int(command),
                       local_command_xy=_numeric(result["local_command_xy"]),
                       ego_fut_preds=_numeric(result["ego_fut_preds"]))
        trajectory, speed, target = validate_vad_observation(vad_obs)
        row = dict(speed_mps=float(speed), vad_infer_ms=(plan_start - infer_start) * 1000.,
                   n_traffic_cone_raw=0)
        step = offer = None
        if self.arm != "VAD":
            detections = result["pts_bbox"]
            fields = {name: _numeric(detections[name]) for name in _BOX_FIELDS}
            fields.update({name: _numeric(detections[name]) for name in _MAP_FIELDS
                           if detections.get(name) is not None})
            imu = sensors["IMU"]
            step = vad_pts_bbox_to_hc_obs(decision_ns, speed, imu[0], imu[-1] - np.pi / 2.,
                                          target, trajectory, score_threshold=self.threshold, **fields)
            scores = fields["scores_3d"]
            row["n_traffic_cone_raw"] = int(np.count_nonzero(
                (fields["labels_3d"] == 5) & (scores >= self.threshold) & (scores <= 1.)))
            if self.worker is not None:
                offer = self.worker.request(step)
        receipt = _arbitrate(self.adapter, vad_obs, step, offer, audit=row)
        applied = receipt.u_applied
        if self.worker is not None:
            # hc-ipc/1 binds feedback to the one pending decision_ns and names
            # its u_applied payload "applied". Extra wire fields are rejected.
            self.worker.request(dict(cmd="feedback", applied=asdict(applied)))
        row["plan_ms"] = (time.perf_counter() - plan_start) * 1000.
        control = carla.VehicleControl(**asdict(applied)) if carla is not None else applied
        self.step += 1
        self._log(row, decision_ns, receipt, step, offer, feature)
        row["step_ms"] = (time.perf_counter() - step_start) * 1000.
        self.telemetry_steps.append(row)
        if self.step % 100 == 0:
            self._flush()
        return control

    def _log(self, row, decision_ns, receipt, step, offer, feature):
        row.update(step=self.step, decision_ns=decision_ns, ego_lcf_feat_8=feature,
                   u_base=asdict(receipt.u_base), u_applied=asdict(receipt.u_applied),
                   overlay_override=receipt.u_base != receipt.u_applied,
                   arbitration_reason=receipt.arbitration_reason, trace_digest=receipt.trace_digest,
                   emergency_active=receipt.arbitration_reason == "visible_emergency",
                   trigger_activate=bool(offer.get("trigger_activate")) if offer else False,
                   phase=offer.get("phase") if offer else None,
                   selected_contract_id=offer.get("selected_contract_id") if offer else None)
        if step is not None:
            row.update(n_front=len(step["visible_front_tracks"]), n_side=len(step["visible_side_tracks"]),
                       n_rear=len(step["visible_rear_tracks"]), n_occluder=len(step["front_cues"]),
                       map_geometry_valid=step["ego"]["geometry_valid"])
        if self.metric_paths:
            self.metric_info[self.step] = self.get_metric_info()

    def _flush(self):
        for path in self.metric_paths:
            _write_json(path, self.metric_info)
        if self.telemetry_path:
            rows = self.telemetry_steps
            n = len(rows)
            overrides = sum(r["overlay_override"] for r in rows)
            emergencies = sum(r["emergency_active"] for r in rows)
            triggers = sum(r["trigger_activate"] for r in rows)
            preventive = [r for r in rows if r["arbitration_reason"].startswith("preventive_contract:")]
            plans = sorted(r["plan_ms"] for r in rows)
            summary = dict(
                total_steps=n, override_steps=overrides, override_rate=overrides / n if n else 0.,
                emergency_steps=emergencies, emergency_rate=emergencies / n if n else 0.,
                preventive_steps=len(preventive),
                preventive_override_steps=sum(r["overlay_override"] for r in preventive),
                trigger_activate_steps=triggers, trigger_rate=triggers / n if n else 0.,
                unmapped_contract_steps=sum(not r["contract_mapped"] for r in rows),
                n_traffic_cone_raw=sum(r["n_traffic_cone_raw"] for r in rows),
                p95_plan_ms=plans[math.ceil(.95 * n) - 1] if n else None)
            for key in ("plan_ms", "step_ms", "vad_infer_ms", "speed_mps"):
                summary["mean_" + key] = math.fsum(r[key] for r in rows) / n if n else None
            if self.arm != "VAD":
                summary.update({key: sum(r[key] for r in rows)
                                for key in ("n_front", "n_side", "n_rear", "n_occluder")})
                summary["map_geometry_valid_steps"] = sum(r["map_geometry_valid"] for r in rows)
            _write_json(self.telemetry_path, dict(
                track="B2D-N", arm_name=self.arm, save_name=self.save_name, config_digest=self.config_digest,
                worker_ack=self.worker_ack, perception_adapter_version=PERCEPTION_ADAPTER_VERSION,
                perception_adapter_digest=perception_adapter_digest(self.threshold),
                perception_score_threshold=self.threshold, summary=summary, steps=rows))

    def destroy(self):
        try:
            self._flush()
        finally:
            worker, self.worker = self.worker, None
            backend, self.vad_backend = getattr(self, "vad_backend", None), None
            try:
                if worker is not None:
                    worker.close()
            finally:
                if hasattr(backend, "close"):
                    backend.close()
