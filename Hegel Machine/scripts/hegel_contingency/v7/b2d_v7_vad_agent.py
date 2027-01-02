"""Bench2Drive VAD with an in-process hc-ipc/3 planner and a replayable sensor boundary."""
from hashlib import sha256
import math
from numbers import Integral
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from b2d_vad_agent import (
    AutonomousAgent, HegelB2DVadAgent, Track, _BOX_FIELDS, _CAMERAS, _DEFAULT_SCORE,
    _MAP_FIELDS, _SENSOR_IDS, _TICK_NS, _ZooBackend, _sensor_readings, _threshold,
    _write_json, carla,
)
from hegel_contingency.canonical import canonical_digest
from hegel_contingency.ipc_protocol import decode_msg
from hegel_contingency.track_n_vad import (
    select_vad_command_index, vad_xy_to_carla_local, validate_vad_observation,
)
from hegel_contingency.v7.corridor import build_corridor
from hegel_contingency.v7.maneuver_planner import ManeuverPlannerV7, _road_support
from hegel_contingency.v7.observations import (
    SCHEMA_VERSION, NavigationIntentV7, ObservationV7, TemporalMemoryV7,
    vad_map_v7, vad_obstacles_v7,
)
from hegel_contingency.v7.tracker import PathConsistentTrackerV7


def get_entry_point():
    return "HegelB2DV7VadAgent"


def _route_local(planner, sensors, target, smoothed_pos=None):
    """Project the RoutePlanner deque with the Zoo GPS sign and compass convention."""
    if not getattr(planner, "route", None):
        return (target,)
    pos = smoothed_pos if smoothed_pos is not None else planner.gps_to_location(sensors["GPS"][:2])
    compass = sensors["IMU"][-1]
    c, s = np.cos(compass), np.sin(compass)
    rotation = np.array([[c, -s], [s, c]])
    points = []
    previous = None
    remaining = 65.
    for node, _ in planner.route:
        delta = np.array([node[0] - pos[0], pos[1] - node[1]])
        point = (rotation @ delta)[::-1]
        if not points:
            if point[0] <= 0.:
                previous = point
                continue
            if previous is None:
                previous = np.zeros(2)
            else:
                # Retain the last passed anchor, but count only from the axle crossing.
                points.append(tuple(previous))
                fraction = -previous[0] / (point[0] - previous[0])
                previous = previous + fraction * (point - previous)
        segment = point - previous
        distance = math.hypot(*segment)
        if distance >= remaining:
            points.append(tuple(previous + segment * (remaining / distance)))
            break
        points.append(tuple(point))
        previous = point
        remaining -= distance
    return tuple(points) or (target,)


def _camera_digest(frame):
    # Cover every byte of small replay images, or 128 evenly spaced raw blocks.
    raw = np.ascontiguousarray(frame).view(np.uint8).ravel()
    if raw.size > 8192:
        starts = np.linspace(0, raw.size - 64, 128, dtype=np.intp)
        raw = raw[starts[:, None] + np.arange(64)]
    return sha256(raw).hexdigest()


def _pedals(control):
    return {k: float(getattr(control, k)) for k in ("throttle", "brake", "steer")}


def _bound(value):
    return round(float(value), 2) if math.isfinite(value) else None


def _kinematics(actor):
    return dict(track_id=actor.track_id, cls=actor.classification,
                x=float(actor.center_xy[0]), y=float(actor.center_xy[1]),
                yaw=float(actor.yaw_rad), vx=float(actor.velocity_xy[0]),
                vy=float(actor.velocity_xy[1]), length=actor.length_m, width=actor.width_m)


class HegelB2DV7VadAgent(AutonomousAgent):
    sensors = HegelB2DVadAgent.sensors

    def setup(self, path_to_conf_file, *, vad_backend=None):
        self.track = Track.SENSORS
        parts = str(path_to_conf_file).split("+")
        self.save_name = parts[-1] if len(parts) > 1 else time.strftime("%Y%m%d_%H%M%S")
        if not self.save_name or Path(self.save_name).name != self.save_name:
            raise ValueError("invalid Bench2Drive save_name")
        config = decode_msg(Path(parts[0]).read_text(encoding="utf-8"))
        self.arm = config["arm"]
        self.tracker = PathConsistentTrackerV7(self.arm)
        self.adapter = self.tracker.adapter
        if carla is not None:
            self.adapter.agent.prev_control = carla.VehicleControl()
        self.planner = ManeuverPlannerV7() if self.arm == "VAD_V7_MANEUVER" else None
        self.memory = TemporalMemoryV7()
        self.threshold = _threshold(config.get("perception_score_threshold", _DEFAULT_SCORE))
        self.origin_time = self.origin_frame = self.previous_ns = None
        self._gps_pos = None
        self.last_observation = self.last_plan = None
        self.telemetry_steps = []
        self._supp0_debug_count = 0
        self.telemetry_path = None
        if config.get("telemetry_path"):
            self.telemetry_path = Path(config["telemetry_path"])
        elif config.get("telemetry_dir"):
            self.telemetry_path = Path(config["telemetry_dir"]) / (self.save_name + "_telemetry.json")
        if vad_backend is None:
            vad_backend = getattr(self, "vad_backend", None)
        self.vad_backend = _ZooBackend(config) if vad_backend is None else vad_backend
        backend = type(self.vad_backend)
        self.binding = dict(schema=SCHEMA_VERSION, arm=self.arm,
                            backend=backend.__module__ + "." + backend.__qualname__,
                            device=str(getattr(self.vad_backend, "device", "replay")),
                            perception_score_threshold=self.threshold,
                            vad_config_path=config.get("vad_config_path"),
                            vad_ckpt_path=config.get("vad_ckpt_path"))
        self.worker_binding_digest = canonical_digest(self.binding)

    def _epochs(self, input_data, timestamp):
        frames = [int(value[0]) for value in (input_data[k] for k in _SENSOR_IDS)
                  if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], Integral)]
        if self.origin_time is None:
            self.origin_time, self.origin_frame = timestamp, max(frames, default=0)
        tick = round((timestamp - self.origin_time) * 20)
        decision = self.origin_frame + tick
        capture = min(frames, default=decision)
        if capture < 0 or max(frames, default=decision) > decision:
            raise ValueError("invalid VAD sensor epoch")
        return tick * _TICK_NS, decision, capture

    def _update_gps(self, measurement, compass, ds):
        """Fuse odometry and GPS only for projecting the V7 route."""
        measured = np.asarray(measurement[:2], dtype=float)
        if self._gps_pos is not None:
            # Forward = sin(compass) * dx - cos(compass) * dy in planner coordinates.
            predicted = self._gps_pos + [ds * math.sin(compass), -ds * math.cos(compass)]
            if math.hypot(*(measured - predicted)) <= 6.:
                self._gps_pos = .85 * predicted + .15 * measured
                return
        self._gps_pos = measured.copy()

    def _observe(self, sensors, ns, capture, result):
        inputs = dict(sensors, timestamp_ns=ns, command_near=result["command_near"],
                      local_command_xy=result["local_command_xy"], ego_fut_preds=result["ego_fut_preds"])
        trajectory, speed, target = validate_vad_observation(inputs)
        local = tuple(vad_xy_to_carla_local(target))
        dt = .05 if self.previous_ns is None else (ns - self.previous_ns) * 1.e-9
        planner = getattr(self.vad_backend, "planner", None)
        if getattr(planner, "route", None):
            self._update_gps(planner.gps_to_location(sensors["GPS"][:2]), sensors["IMU"][-1], speed * dt)
        waypoints = _route_local(planner, sensors, local, self._gps_pos)
        nav = NavigationIntentV7(select_vad_command_index(inputs["command_near"]) + 1, local, waypoints)
        detections = result["pts_bbox"]
        obstacles = vad_obstacles_v7(*(detections[k] for k in _BOX_FIELDS),
                                     score_threshold=self.threshold)
        lines = vad_map_v7(*(detections.get(k) for k in _MAP_FIELDS),
                           score_threshold=self.threshold)
        self.previous_ns = ns
        obstacles, lines = self.memory.update(obstacles, lines, float(speed), sensors["IMU"][5], dt)
        return inputs, ObservationV7(float(speed), vad_xy_to_carla_local(trajectory), nav,
                                     obstacles, lines, self.memory.progress_m, self.memory.distance_m,
                                     capture_frame=capture)

    def run_step(self, input_data, timestamp):
        start = time.perf_counter()
        sensors = _sensor_readings(input_data)
        ns, decision, capture = self._epochs(input_data, timestamp)
        if isinstance(self.vad_backend, _ZooBackend) and self.vad_backend.planner is None:
            self.vad_backend.set_route(self._global_plan, self._global_plan_world_coord[0][0].location)
        feature = self.adapter.ego_lcf_feat_8
        steer_actual = float(self.adapter.prev_control.steer)
        infer_start = time.perf_counter()
        result = self.vad_backend.infer(sensors, ns, feature)
        plan_start = time.perf_counter()
        inputs, obs = self._observe(sensors, ns, capture, result)
        self.last_observation = obs
        corridor = build_corridor(obs)
        plan = self.last_plan = self.planner.plan(obs, road=corridor) if self.planner is not None else None
        control = self.tracker.issue(inputs, obs.native_trajectory_xy, plan)
        plan_ms = (time.perf_counter() - plan_start) * 1000.

        peak = 0.
        if isinstance(self.vad_backend, _ZooBackend) and self.binding["device"].startswith("cuda"):
            import torch
            peak = torch.cuda.max_memory_allocated(self.vad_backend.device) / (1024. ** 2)
        start_s, end_s = corridor.obstruction_start_s, corridor.obstruction_end_s
        max_map_x = max((float(np.max(line.points_xy[:, 0])) for line in obs.map_polylines), default=0.)
        support = _road_support(corridor)
        i20 = min(40, len(corridor.s) - 1)
        valid = np.isfinite(corridor.y_left_road) & np.isfinite(corridor.y_right_road)
        row = dict(
            step=len(self.telemetry_steps), decision_ns=ns, decision_frame=decision,
            capture_frame=capture, measurement_age_s=(decision - capture) * .05,
            speed_mps=obs.speed_mps, steer_actual=steer_actual,
            progress_m=obs.progress_m, distance_m=obs.distance_m,
            accel_mps2=float(sensors["IMU"][0]), ego_lcf_feat_8=feature,
            camera_frame_digests={name: _camera_digest(sensors[name]) for name, *_ in _CAMERAS},
            temporal_memory_digest=self.memory.temporal_memory_digest,
            native_trajectory_xy=obs.native_trajectory_xy.tolist(),
            command_near=obs.navigation.command_near,
            local_command_xy=np.asarray(obs.navigation.local_command_xy).tolist(),
            navigation_waypoints_local=np.asarray(obs.navigation.navigation_waypoints_local).tolist(),
            corridor_summary=dict(
                navigation_valid=corridor.navigation_valid, road_support_m=support,
                yl_road_0=_bound(corridor.y_left_road[0]), yl_lane_0=_bound(corridor.y_left_lane[0]),
                yr_lane_0=_bound(corridor.y_right_lane[0]), yr_road_0=_bound(corridor.y_right_road[0]),
                yl_road_20=_bound(corridor.y_left_road[i20]), yr_lane_20=_bound(corridor.y_right_lane[i20]),
                valid_frac=round(float(valid[corridor.s <= 30.].mean()), 3),
                l0=round(corridor.l0, 3), native_corridor_blocked=corridor.native_corridor_blocked,
                obstruction_start_s=round(start_s, 2) if math.isfinite(start_s) else None,
                obstruction_end_s=round(end_s, 2) if math.isfinite(end_s) else None,
                n_map_lines=len(obs.map_polylines), map_s_max=round(max_map_x, 2)),
            tracker_state=self.tracker.state, u_native=_pedals(self.adapter.last_receipt.u_base),
            u_issued=_pedals(control), maneuver_id=plan.maneuver if plan else "native",
            maneuver_owner=self.tracker.maneuver_owner,
            verified_return_or_abort=bool(plan and plan.verified_return_or_abort),
            verified_progress_recovery=bool(plan and plan.verified_progress_recovery),
            legal_hold=corridor.legal_hold,
            crossing_actors_kinematics=[_kinematics(o) for o in obs.obstacles],
            plan_ms=plan_ms, vad_infer_ms=(plan_start - infer_start) * 1000.,
            vram_peak_mb=peak, worker_binding_digest=self.worker_binding_digest)
        if plan:
            row.update(contingencies=list(plan.contingencies),
                       target_speed_mps=float(plan.target_speed_mps))
            if plan.maneuver != "native":
                row["trajectory_xy"] = np.asarray(plan.trajectory_xy).tolist()
        row["step_ms"] = (time.perf_counter() - start) * 1000.
        self.telemetry_steps.append(row)
        periodic = row["step"] % 100 == 0
        debug_zero = support == 0. and self._supp0_debug_count < 15
        if debug_zero:
            self._supp0_debug_count += 1
        if periodic or debug_zero:
            row["map_lines_debug"] = []
            for line in obs.map_polylines[:40]:
                pts = line.points_xy
                row["map_lines_debug"].append([
                    line.kind, round(line.confidence, 2),
                    round(float(pts[:, 0].min()), 1), round(float(pts[:, 0].max()), 1),
                    round(float(pts[:, 1].mean()), 2),
                    round(float(pts[0, 0]), 1), round(float(pts[-1, 0]), 1)])
        if periodic:
            self._flush()
        return control

    def _flush(self):
        if self.telemetry_path is None:
            return
        rows = self.telemetry_steps
        plans = sorted(r["plan_ms"] for r in rows)
        summary = dict(total_steps=len(rows),
                       p95_plan_ms=plans[math.ceil(.95 * len(rows)) - 1] if rows else None)
        _write_json(self.telemetry_path, dict(
            track="B2D-N", schema=SCHEMA_VERSION, arm_name=self.arm, save_name=self.save_name,
            worker_binding=self.binding, worker_binding_digest=self.worker_binding_digest,
            summary=summary, steps=rows))

    def destroy(self):
        try:
            self._flush()
        finally:
            backend, self.vad_backend = self.vad_backend, None
            if hasattr(backend, "close"):
                backend.close()
