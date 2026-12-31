"""Immutable hc-ipc/2 observations for the Python 3.8 producer and worker.

Positions are signed box centres in metres, with x forward and y right.
Heading is measured from forward towards right. Commands are always ordered
as throttle, brake, steer. Wire decoders require explicit sensor channels
even when a channel carries an empty list.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from typing import Optional, Tuple

import numpy as np


SCHEMA_VERSION = "hc-ipc/2"
XY = Tuple[float, float]
CommandTuple = Tuple[float, float, float]
VAD_LIDAR_TO_EGO_X_M = -0.39
_VAD_CLASSES = ("vehicle", "vehicle", "vehicle", "cyclist", None, None, None,
                "pedestrian", None)
_ENCODE = json.JSONEncoder(sort_keys=True, allow_nan=False, separators=(",", ":"),
                           default=vars).encode


def _real(value):
    if type(value) not in (float, int) and not isinstance(value, (np.integer, np.floating)):
        raise ValueError("expected a real scalar")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError("out-of-range scalar") from exc
    if not math.isfinite(value):
        raise ValueError("non-finite scalar")
    return value


def _sequence(values):
    if not isinstance(values, (tuple, list, np.ndarray)) or (
            isinstance(values, np.ndarray) and values.ndim == 0):
        raise ValueError("expected an ordered sequence")
    return values


def _row(values, size=2):
    if len(_sequence(values)) != size:
        raise ValueError("expected a row of length %d" % size)
    return tuple(_real(v) for v in values)


def _command(values):
    if hasattr(values, "as_tuple"):
        values = values.as_tuple()
    t, b, s = _row(values, 3)
    if not (0. <= t <= 1. and 0. <= b <= 1. and -1. <= s <= 1.):
        raise ValueError("command outside actuator range")
    return t, b, s


def _floats(obj, *fields):
    for name in fields:
        object.__setattr__(obj, name, _real(getattr(obj, name)))


class _Record:
    _optional = ()

    def to_dict(self):
        """Return a detached tree of dicts, lists and JSON scalars."""
        return json.loads(_ENCODE(self))

    @classmethod
    def from_dict(cls, payload):
        if type(payload) is not dict:
            raise ValueError("expected a wire object")
        keys = cls.__dataclass_fields__.keys()
        if payload.keys() - keys or (keys - payload.keys()).difference(cls._optional):
            raise ValueError("missing or undeclared field in " + cls.__name__)
        return cls(**payload)


@dataclass(frozen=True)
class TrackV6(_Record):
    track_id: Optional[str] = None
    center_xy: XY = (0., 0.)
    yaw_rad: float = 0.
    length_m: float = 4.8
    width_m: float = 2.
    velocity_xy: Optional[XY] = None
    velocity_valid: Optional[bool] = None
    classification: str = "unknown"
    confidence: float = 1.
    pos_sigma_m: float = 0.
    vel_sigma_mps: float = 0.
    observation_age_s: float = 0.
    occluder_capable: bool = False
    _optional = ("track_id", "velocity_xy", "velocity_valid")

    def __post_init__(self):
        _floats(self, "yaw_rad", "length_m", "width_m", "confidence", "pos_sigma_m",
                "vel_sigma_mps", "observation_age_s")
        object.__setattr__(self, "center_xy", _row(self.center_xy))
        if self.velocity_xy is not None:
            object.__setattr__(self, "velocity_xy", _row(self.velocity_xy))
        if self.velocity_valid is None:
            object.__setattr__(self, "velocity_valid", self.velocity_xy is not None)
        if type(self.velocity_valid) is not bool or (self.velocity_valid and self.velocity_xy is None):
            raise ValueError("velocity_valid requires a measured velocity")
        if self.track_id is not None and type(self.track_id) is not str:
            raise ValueError("expected a string track_id")
        if (type(self.occluder_capable) is not bool or type(self.classification) is not str
                or self.classification not in ("vehicle", "cyclist", "pedestrian", "static", "unknown")
                or min(self.length_m, self.width_m) <= 0. or not 0. <= self.confidence <= 1.
                or min(self.pos_sigma_m, self.vel_sigma_mps, self.observation_age_s) < 0.):
            raise ValueError("invalid track geometry, class or uncertainty")

    @classmethod
    def from_dict(cls, payload):
        if (type(payload) is dict and "velocity_valid" in payload
                and type(payload["velocity_valid"]) is not bool):
            raise ValueError("expected a boolean velocity_valid")
        return super().from_dict(payload)


@dataclass(frozen=True)
class MapPolylineV6(_Record):
    points_xy: Tuple[XY, ...]
    lane_class: str
    confidence: float = 1.
    observation_age_s: float = 0.

    def __post_init__(self):
        _floats(self, "confidence", "observation_age_s")
        object.__setattr__(self, "points_xy", tuple(_row(p) for p in _sequence(self.points_xy)))
        if (len(self.points_xy) < 2 or not 0. <= self.confidence <= 1. or self.observation_age_s < 0.
                or type(self.lane_class) is not str
                or self.lane_class not in ("divider", "boundary", "ped_crossing", "stop_line", "centerline")):
            raise ValueError("invalid map polyline")


@dataclass(frozen=True)
class EgoStateV6(_Record):
    speed_mps: float = 0.
    accel_mps2: float = 0.
    yaw_rate_radps: float = 0.
    steer_actual: float = 0.
    length_m: float = 4.8
    width_m: float = 2.
    wheelbase_m: float = 2.875
    speed_limit_mps: float = 50. / 3.6
    red_light_stop_dist_m: Optional[float] = None
    stop_sign_dist_m: Optional[float] = None
    lane_width_m: float = 3.5
    left_boundary_m: float = -1.75
    right_boundary_m: float = 1.75
    geometry_valid: bool = True
    geometry_source: str = "perception"
    _optional = ("wheelbase_m", "red_light_stop_dist_m", "stop_sign_dist_m")

    def __post_init__(self):
        _floats(self, "speed_mps", "accel_mps2", "yaw_rate_radps", "steer_actual",
                "length_m", "width_m", "wheelbase_m", "speed_limit_mps", "lane_width_m",
                "left_boundary_m", "right_boundary_m")
        for name in ("red_light_stop_dist_m", "stop_sign_dist_m"):
            if getattr(self, name) is not None:
                _floats(self, name)
                if getattr(self, name) < 0.:
                    raise ValueError("negative stop distance")
        if (min(self.speed_mps, self.speed_limit_mps) < 0. or abs(self.steer_actual) > 1.
                or min(self.length_m, self.width_m, self.wheelbase_m, self.lane_width_m) <= 0.
                or type(self.geometry_valid) is not bool or type(self.geometry_source) is not str
                or self.geometry_source not in ("perception", "map")
                or (self.geometry_valid and not self.left_boundary_m < 0. < self.right_boundary_m)):
            raise ValueError("invalid ego state or signed lane boundaries")


@dataclass(frozen=True)
class ObservationV6(_Record):
    capture_frame: int = 0
    decision_frame: int = 0
    decision_ns: int = 0
    measurement_age_s: float = 0.
    ego: EgoStateV6 = EgoStateV6()
    ego_pose_history: Tuple[Tuple[float, float, float, float], ...] = ()
    applied_command_history: Tuple[CommandTuple, ...] = ()
    native_trajectory_xy: Optional[Tuple[XY, ...]] = None
    native_command: CommandTuple = (0., 0., 0.)
    native_controller_state_digest: str = ""
    tracks: Tuple[TrackV6, ...] = ()
    map_polylines: Tuple[MapPolylineV6, ...] = ()
    route_waypoints_local: Tuple[XY, ...] = ()
    schema: str = SCHEMA_VERSION
    _optional = ("native_trajectory_xy",)

    def __post_init__(self):
        _floats(self, "measurement_age_s")
        if type(self.ego) is not EgoStateV6:
            raise ValueError("expected EgoStateV6")
        for name, cls in (("tracks", TrackV6), ("map_polylines", MapPolylineV6)):
            values = tuple(_sequence(getattr(self, name)))
            if any(type(v) is not cls for v in values):
                raise ValueError("invalid " + name)
            object.__setattr__(self, name, values)
        for name in ("route_waypoints_local", "native_trajectory_xy"):
            points = getattr(self, name)
            if name == "native_trajectory_xy" and points is None:
                continue
            rows = tuple(_row(p) for p in _sequence(points))
            if name == "native_trajectory_xy" and not rows:
                raise ValueError("expected future trajectory points")
            object.__setattr__(self, name, rows)
        poses = tuple(_row(p, 4) for p in _sequence(self.ego_pose_history))
        if any(p[3] < 0. for p in poses):
            raise ValueError("negative ego speed in history")
        object.__setattr__(self, "ego_pose_history", poses)
        history = tuple(_command(c) for c in _sequence(self.applied_command_history))
        object.__setattr__(self, "applied_command_history", history)
        object.__setattr__(self, "native_command", _command(self.native_command))

    @classmethod
    def from_dict(cls, payload):
        if type(payload) is not dict or "ego" not in payload:
            raise ValueError("missing ego observation")
        data = dict(payload, ego=EgoStateV6.from_dict(payload["ego"]))
        for key, record in (("tracks", TrackV6), ("map_polylines", MapPolylineV6)):
            data[key] = tuple(record.from_dict(row) for row in _sequence(payload.get(key)))
        obs = super().from_dict(data)
        validate_observation_v6(obs)
        return obs


def validate_observation_v6(obs, last_decision_ns=-1, last_capture_frame=-1):
    """Validate the causal boundary and return the canonical SHA-256 digest.

    Nested records validate and copy sensor values at construction. A later
    decision may reuse an aged capture but may never go backwards in frames.
    """
    if type(obs) is not ObservationV6 or type(obs.schema) is not str or obs.schema != SCHEMA_VERSION:
        raise ValueError("expected hc-ipc/2")
    if any(type(v) is not int or v < 0 for v in (obs.capture_frame, obs.decision_frame, obs.decision_ns)):
        raise ValueError("expected nonnegative integer frame and time fields")
    if any(type(v) is not int or v < -1 for v in (last_decision_ns, last_capture_frame)):
        raise ValueError("invalid previous decision time or capture frame")
    if obs.capture_frame > obs.decision_frame or obs.capture_frame < last_capture_frame:
        raise ValueError("future or regressing capture_frame")
    if obs.decision_ns <= last_decision_ns:
        raise ValueError("non-increasing decision_ns")
    if obs.measurement_age_s < 0. or type(obs.native_controller_state_digest) is not str:
        raise ValueError("invalid measurement age or native controller digest")
    return sha256(_ENCODE(obs).encode("utf-8")).hexdigest()


def observation_digest(obs):
    return validate_observation_v6(obs)


def vad_detections_to_tracks_v6(boxes_3d, scores_3d, labels_3d, score_threshold=0.35,
                                observation_age_s=0.0, lidar_to_ego_x_m=VAD_LIDAR_TO_EGO_X_M):
    """Return (tracks, n_traffic_cone_raw) for score-qualified B2D detections.

    Bench2DriveZoo d9caa0af mmcv/datasets/prepare_B2D.py stores box yaw
    as -heading_lidar - pi/2. Swapping right and forward maps the heading
    to pi/2 - heading_lidar, i.e. box yaw + pi, wrapped to [-pi, pi).
    The LiDAR origin is behind the ego centre. Only positions need the
    translation. Seven-column boxes have no measured velocity.
    """
    threshold, age = _real(score_threshold), _real(observation_age_s)
    lidar_to_ego_x_m = _real(lidar_to_ego_x_m)
    boxes, scores, labels = map(np.asarray, (boxes_3d, scores_3d, labels_3d))
    if not 0. <= threshold <= 1. or age < 0.:
        raise ValueError("invalid threshold or observation age")
    if boxes.shape in ((0,), (0, 7), (0, 9)) and scores.shape == labels.shape == (0,):
        return (), 0
    if (boxes.ndim != 2 or boxes.shape[1] not in (7, 9)
            or scores.shape != (len(boxes),) or labels.shape != scores.shape
            or labels.dtype.kind not in "iu" or scores.dtype.kind not in "iuf"
            or boxes.dtype.kind not in "iuf" or not np.isfinite(scores).all()
            or not np.isfinite(boxes).all() or np.any((scores < 0.) | (scores > 1.))
            or np.any((labels < 0) | (labels >= len(_VAD_CLASSES)))):
        raise ValueError("invalid VAD boxes, scores or class labels")
    # Preserve the inclusive threshold in the tensor's floating point dtype.
    keep = scores >= threshold
    cones = int(np.count_nonzero(keep & (labels == 5)))
    tracks = []
    for i in np.flatnonzero(keep):
        label = int(labels[i])
        kind = _VAD_CLASSES[label]
        if kind is None:
            continue
        box = boxes[i]
        length = float(box[4])
        tracks.append(TrackV6(
            center_xy=(float(box[1]) + lidar_to_ego_x_m, box[0]),
            yaw_rad=float(box[6]) % math.tau - math.pi,
            length_m=length, width_m=box[3],
            velocity_xy=(box[8], box[7]) if len(box) == 9 else None,
            classification=kind, confidence=scores[i], observation_age_s=age,
            occluder_capable=label in (1, 2) or (label == 0 and length >= 4.8)))
    return tuple(tracks), cones
