"""Sensor-only hc-ipc/3 inputs. Local metres are (forward, right)."""
from collections import deque
from dataclasses import dataclass, replace
from hashlib import sha256
import math
from typing import Optional, Sequence, Tuple

import numpy as np

from ..track_n_vad import vad_xy_to_carla_local


SCHEMA_VERSION = "hc-ipc/3"
VAD_LIDAR_TO_EGO_X_M = -.39
XY = Tuple[float, float]
_DETECTIONS = ("car", "van", "truck", "cyclist", "traffic_sign", "traffic_cone",
               "traffic_light", "pedestrian", "static_barrier")
_MAP = ("broken_divider", "solid_boundary", "double_solid", "centerline",
        "traffic_light_line", "stop_sign_line")
STATIC_OBSTRUCTIONS = ("stationary_vehicle", "traffic_cone", "static_barrier")


@dataclass(frozen=True)
class ObstacleV7:
    track_id: str
    center_xy: XY
    classification: str
    yaw_rad: float = 0.
    length_m: float = 4.8
    width_m: float = 2.
    velocity_xy: XY = (0., 0.)
    confidence: float = 1.
    occluder_capable: bool = False


@dataclass(frozen=True)
class MapPolylineV7:
    points_xy: Sequence[XY]
    kind: str
    confidence: float = 1.


@dataclass(frozen=True)
class NavigationIntentV7:
    """Only the RoutePlanner command, target and ordered route points."""
    command_near: int
    local_command_xy: Optional[XY]
    navigation_waypoints_local: Sequence[XY] = ()


@dataclass(frozen=True)
class ObservationV7:
    speed_mps: float
    native_trajectory_xy: Sequence[XY]
    navigation: NavigationIntentV7
    obstacles: Tuple[ObstacleV7, ...] = ()
    map_polylines: Tuple[MapPolylineV7, ...] = ()
    progress_m: float = 0.
    distance_m: float = 0.
    capture_frame: Optional[int] = None
    schema: str = SCHEMA_VERSION


def _qualified(scores, labels, count, nclasses, threshold):
    if scores.shape != (count,) or labels.shape != (count,):
        raise ValueError("inconsistent VAD tensor lengths")
    return np.flatnonzero((scores >= threshold) & (scores <= 1.)
                          & (labels >= 0) & (labels < nclasses))


def vad_obstacles_v7(boxes, scores, labels, score_threshold=.35):
    """Decode B2D LiDAR boxes, retaining physical obstacles and signal cues."""
    boxes, scores, labels = map(np.asarray, (boxes, scores, labels))
    if len(boxes) and (boxes.ndim != 2 or boxes.shape[1] not in (7, 9)):
        raise ValueError("expected seven or nine VAD box columns")
    result = []
    for i in _qualified(scores, labels, len(boxes), len(_DETECTIONS), score_threshold):
        box = boxes[i]
        if not np.isfinite(box).all() or min(box[3], box[4]) <= 0.:
            continue
        label = int(labels[i])
        kind = _DETECTIONS[label]
        length = float(box[4])
        velocity = (float(box[8]), float(box[7])) if len(box) == 9 else (0., 0.)
        if label <= 2:
            kind = "moving_vehicle" if math.hypot(*velocity) > .5 else "stationary_vehicle"
        result.append(ObstacleV7(
            "vad-%d" % i, (float(box[1]) + VAD_LIDAR_TO_EGO_X_M, float(box[0])), kind,
            float(box[6]) % math.tau - math.pi, length, float(box[3]), velocity,
            float(scores[i]), label in (1, 2) or (label == 0 and length >= 4.2)))
    return tuple(result)


def vad_map_v7(points, scores, labels, score_threshold=.35):
    if points is None or scores is None or labels is None or not len(points):
        return ()
    points, scores, labels = map(np.asarray, (points, scores, labels))
    if points.ndim != 3 or points.shape[2] < 2 or points.shape[1] < 2:
        raise ValueError("expected VAD polylines")
    keep = _qualified(scores, labels, len(points), len(_MAP), score_threshold)
    xy = points[keep, :, :2].astype(float)
    xy[:, :, 1] += VAD_LIDAR_TO_EGO_X_M
    valid = np.isfinite(xy).all(axis=(1, 2))
    local = vad_xy_to_carla_local(xy[valid])
    return tuple(MapPolylineV7(row, _MAP[int(labels[i])], float(scores[i]))
                 for row, i in zip(local, keep[valid]))


class TemporalMemoryV7:
    """Three seconds of odometry and at most five missed 20 Hz measurements."""

    def __init__(self):
        self.distance_m = self.progress_m = self._time = 0.
        self._history = deque([(0., 0.)])
        self._static = []
        self._moving = []
        self._lines = []

    def update(self, obstacles, map_polylines, speed_mps, yaw_rate_radps=0., dt=.05):
        ds = speed_mps * dt
        self.distance_m += ds
        self._time += dt
        self._history.append((self._time, self.distance_m))
        while self._history[0][0] < self._time - 3. - 1e-9:
            self._history.popleft()
        self.progress_m = self.distance_m - self._history[0][1]

        # Motion-compensate remembered measurements into this tick's ego frame.
        turn = yaw_rate_radps * dt
        c, s = math.cos(turn), math.sin(turn)
        rotation = np.array([[c, -s], [s, c]])
        delta = np.array([ds * math.cos(turn / 2.), ds * math.sin(turn / 2.)])
        obstacles = list(obstacles)
        parked = []
        retained = []
        for o, age, origin, streak in self._static:
            if age + dt > .25 + 1e-9:
                continue
            xy = (o.center_xy - delta) @ rotation
            if o.classification == "stationary_vehicle":
                origin = tuple(xy if origin is None else (origin - delta) @ rotation)
                parked.append((xy, origin, streak))
            if any((o.classification == new.classification or
                    (o.classification == "stationary_vehicle" and new.classification == "moving_vehicle"))
                   and math.dist(xy, new.center_xy) < .9 for new in obstacles):
                continue
            # Detection row indices can be reused by the next frame.
            old = replace(o, track_id=o.track_id if age else "past-%g-%s" % (self._time, o.track_id),
                          center_xy=tuple(xy), yaw_rad=o.yaw_rad - turn,
                          velocity_xy=tuple(o.velocity_xy @ rotation), confidence=o.confidence * .8)
            retained.append((old, age + dt, origin, 0))

        current = []
        for i, o in enumerate(obstacles):
            if (o.classification in STATIC_OBSTRUCTIONS
                    or o.classification in ("traffic_sign", "traffic_light")):
                current.append((o, 0., None, 0))
            elif o.classification == "moving_vehicle" and parked:
                # Match the latest center, but measure departure from the last stationary fix.
                distance, j = min((math.dist(xy, o.center_xy), j)
                                  for j, (xy, _, _) in enumerate(parked))
                if distance > .6:
                    continue
                _, origin, streak = parked.pop(j)
                streak += 1
                if (streak < 3 and math.hypot(*o.velocity_xy) < 3.5
                        and math.dist(origin, o.center_xy) <= .35):
                    obstacles[i] = replace(o, classification="stationary_vehicle", velocity_xy=(0., 0.))
                    current.append((obstacles[i], 0., origin, streak))
        self._static = current + retained
        self._update_moving(obstacles, delta, rotation)

        lines = [(line, 0.) for line in map_polylines]
        centers = []
        for line in map_polylines:
            pts = np.asarray(line.points_xy)
            centers.append((line.kind, pts.mean(axis=0),
                            float(pts[:, 0].min()), float(pts[:, 0].max())))
        for line, age in self._lines:
            if age + dt > .25 + 1e-9:
                continue
            xy = (line.points_xy - delta) @ rotation
            center = xy.mean(axis=0)
            mem_min_x, mem_max_x = float(xy[:, 0].min()), float(xy[:, 0].max())
            if not any(k == line.kind and math.dist(center, p) < 1.5
                       and cur_min_x <= mem_min_x + 1. and cur_max_x >= mem_max_x - 1.
                       for k, p, cur_min_x, cur_max_x in centers):
                lines.append((replace(line, points_xy=xy, confidence=line.confidence * .8), age + dt))
        self._lines = lines
        return tuple(obstacles) + tuple(o for o, *_ in retained), tuple(line for line, age in lines)

    def _update_moving(self, obstacles, delta, rotation):
        unmatched = []
        for history, velocity in self._moving:
            last_time = history[-1][0]
            if last_time < self._time - .15 - 1e-9:
                continue
            history = deque(((t, (xy - delta) @ rotation) for t, xy in history), maxlen=history.maxlen)
            velocity = velocity @ rotation
            predicted = history[-1][1] + velocity * (self._time - last_time)
            unmatched.append((history, velocity, predicted))

        self._moving = []
        for i, o in enumerate(obstacles):
            if o.classification != "moving_vehicle":
                continue
            xy = np.asarray(o.center_xy, dtype=float)
            history = None
            if unmatched:
                distance, j = min((math.dist(xy, predicted), j)
                                  for j, (_, _, predicted) in enumerate(unmatched))
                if distance <= 1.5:
                    history = unmatched.pop(j)[0]
                else:
                    distance, j = min((math.dist(xy, hist[-1][1]), j)
                                      for j, (hist, _, _) in enumerate(unmatched))
                    if distance <= 1.8:
                        history = unmatched.pop(j)[0]
            if history is None:
                history = deque(maxlen=6)
            history.append((self._time, xy))
            span = self._time - history[0][0]
            if len(history) >= 3 and span >= .15 - 1e-9:
                # Both endpoints are in the current ego frame, so their difference is world motion.
                v_kin = (xy - history[0][1]) / span
                s_kin, s_vad = math.hypot(*v_kin), math.hypot(*o.velocity_xy)
                if (len(history) >= 6 and span >= .25 - 1e-9
                        and s_kin < .35 and s_vad < 3.5):
                    obstacles[i] = replace(o, classification="stationary_vehicle", velocity_xy=(0., 0.))
                elif (s_vad + 1.5 < s_kin <= 30.
                        and (s_vad < 1. or v_kin @ o.velocity_xy >= 0.)):
                    obstacles[i] = replace(o, velocity_xy=(float(v_kin[0]), float(v_kin[1])))
            self._moving.append((history, np.asarray(obstacles[i].velocity_xy, dtype=float)))
        self._moving.extend((history, velocity) for history, velocity, _ in unmatched)

    @property
    def temporal_memory_digest(self):
        digest = sha256(np.asarray(self._history, dtype="<f8").tobytes())
        for o, age, origin, streak in self._static:
            digest.update(repr((o.track_id, o.classification, o.occluder_capable)).encode())
            digest.update(np.asarray((*o.center_xy, *o.velocity_xy, o.yaw_rad, o.length_m,
                                      o.width_m, o.confidence, age), dtype="<f8").tobytes())
            if origin is not None:
                digest.update(np.asarray((*origin, streak), dtype="<f8").tobytes())
        for history, velocity in self._moving:
            digest.update(np.asarray((len(history), *velocity), dtype="<f8").tobytes())
            digest.update(np.asarray([(t, *xy) for t, xy in history], dtype="<f8").tobytes())
        for line, age in self._lines:
            digest.update(line.kind.encode())
            digest.update(np.asarray((line.confidence, age, len(line.points_xy)), dtype="<f8").tobytes())
            digest.update(np.asarray(line.points_xy, dtype="<f8").tobytes())
        return digest.hexdigest()
