"""Raycast-visible B2D-S with the frozen Track S proposal and V7 path tracking."""
from itertools import groupby
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import b2d_v6_state_agent as v6
from b2d_v7_vad_agent import _kinematics
from hegel_contingency.canonical import canonical_digest
from hegel_contingency.ipc_protocol import decode_msg
from hegel_contingency.v7 import (
    SCHEMA_VERSION, ManeuverPlannerV7, MapPolylineV7, NavigationIntentV7, ObstacleV7,
    ObservationV7, PathConsistentTrackerV7, TemporalMemoryV7, build_corridor,
)


V7_B2DS_ARMS = ("B0_NATIVE", "B0_TRACKER_ONLY", "B0_V7_MANEUVER")
fixtures = v6.fixtures


def get_entry_point():
    return "HegelB2DV7StateAgent"


def _obstacle(track, index):
    kind = track.classification
    if kind == "vehicle":
        kind = "moving_vehicle" if math.hypot(*track.velocity_xy) > .5 else "stationary_vehicle"
    return ObstacleV7("track-%d" % index, track.center_xy, kind, track.yaw_rad,
                      track.length_m, track.width_m, track.velocity_xy,
                      occluder_capable=track.occluder_capable)


def _prop_kind(type_id):
    if not type_id.startswith("static.prop."):
        return None
    if "cone" in type_id:
        return "traffic_cone"
    if any(name in type_id for name in ("barrier", "warning", "debris", "barrel")):
        return "static_barrier"


def _prop_visible(frame, actor, forward):
    # Episode.sight only labels vehicles and walkers. Inspect its same nearest
    # unambiguous solid return, after LargeMap and NONE attribution.
    fixtures.Episode.sight(frame, actor, forward)
    hit = frame.run["rays"][-1]["hits"][0]
    if hit["ambiguous"] or hit["point"] is None:
        return False
    if hit["label"].split(".")[-1] not in ("Static", "Dynamic", "Other", "TrafficSigns",
                                          "TrafficSign", "Fence", "Fences", "GuardRail"):
        return False
    x, y, z = hit["point"]
    return fixtures.inside(actor, frame.api.Location(x=x, y=y, z=z))


def _local(tf, offset, wp):
    x, y = fixtures.project(tf, wp.transform.location)
    return x - offset.x, y - offset.y


def _lane_map(tf, offset, waypoints):
    """Keep V6 lane edges. A divider needs an adjoining lane to support a pass."""
    def topology(item):
        wp, _ = item
        if getattr(wp, "is_junction", False) or not v6._has_lane_neighbors(wp):
            return None, None
        sides = []
        for side in (-1, 1):
            adj = v6._driving_neighbor(wp, side)
            sides.append(None if adj is None else wp.lane_id * adj.lane_id < 0)
        return tuple(sides)

    # V6 merges collinear dividers. Split first when the traffic direction
    # changes, so an opposing section cannot mark a whole straight as opposing.
    for opposing, group in groupby(waypoints, topology):
        segment = list(group)
        if len(segment) < 2:
            continue
        first = segment[0][0]
        x, y = _local(tf, offset, first)
        yaw = math.radians(first.transform.rotation.yaw - tf.rotation.yaw)
        for line in v6._lane_lines(tf, offset, segment):
            kind = "solid_boundary"
            if line.lane_class == "divider":
                u, v = line.points_xy[0]
                right = (v - y) * math.cos(yaw) - (u - x) * math.sin(yaw) > 0.
                kind = "double_solid" if opposing[right] else "broken_divider"
            yield MapPolylineV7(line.points_xy, kind)
        for side, opposite in zip((-1, 1), opposing):
            if opposite is not None:
                centers = tuple(_local(tf, offset, v6._driving_neighbor(wp, side))
                                for wp, _ in segment)
                yield MapPolylineV7(centers, "centerline")


def _native_path(route, target):
    """The six half-second samples expected by ManeuverPlannerV7."""
    points = np.asarray(((0., 0.),) + tuple(route), dtype=float)
    arc = np.r_[0., np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    distance = np.arange(1, 7) * (.5 * target)
    return np.column_stack([np.interp(distance, arc, axis) for axis in points.T])


class HegelB2DV7StateAgent(v6.HegelB2DV6StateAgent):
    def setup(self, path_to_conf_file):
        parts = str(path_to_conf_file).split("+")
        self.save_name = parts[-1] if len(parts) > 1 else time.strftime("%Y%m%d_%H%M%S")
        if not self.save_name or self.save_name in (".", "..") or Path(self.save_name).name != self.save_name:
            raise ValueError("invalid Bench2Drive save_name")
        config = decode_msg(Path(parts[0]).read_text(encoding="utf-8"))
        self.config_digest = canonical_digest(config)
        self.arm_name = config.get("arm", config.get("arm_name"))
        if self.arm_name not in V7_B2DS_ARMS or config.get("use_raycast_visibility", True) is not True:
            raise ValueError("expected a raycast-visible B2D-S V7 arm")
        self.track, self.use_raycast_visibility = v6.Track.MAP, True
        self.max_actor_range_m = float(config.get("max_actor_range_m", 80.))
        self.route_sample_step_m = float(config.get("route_sample_step_m", 2.))
        policy = config.get("policy_config", {})
        limits = dict(a_lat_max=policy.get("a_lat_max", 2.5),
                      ego_brake_mps2=policy.get("ego_brake_mps2", 8.))
        if any(not math.isfinite(v) or v <= 0. for v in
               (self.max_actor_range_m, self.route_sample_step_m, *limits.values())):
            raise ValueError("invalid route, range or planner limits")
        if sys.version_info >= (3, 10):
            self.planner = v6.TrackSPlanner(v6.TrackSConfig(**limits))
            self.planner.reset(self.save_name)
        else:
            self.planner = v6._TrackS38(**limits)
        self.tracker = None if self.arm_name == "B0_NATIVE" else PathConsistentTrackerV7()
        self.maneuver_planner = ManeuverPlannerV7() if self.arm_name == "B0_V7_MANEUVER" else None
        self.memory = TemporalMemoryV7()
        self.binding = dict(schema=SCHEMA_VERSION, arm=self.arm_name, backend=type(self.planner).__name__,
                            device="cpu", policy_config=limits, use_raycast_visibility=True,
                            max_actor_range_m=self.max_actor_range_m, route_sample_step_m=self.route_sample_step_m)
        self.worker_binding_digest = canonical_digest(self.binding)
        self.telemetry_steps, self.metric_info = [], {}
        self.telemetry_path = self.metric_path = None
        if config.get("telemetry_dir"):
            self.telemetry_path = Path(config["telemetry_dir"]) / (self.save_name + "_telemetry.json")
        if os.environ.get("SAVE_PATH"):
            self.metric_path = Path(os.environ["SAVE_PATH"]) / self.save_name / "metric_info.json"
        self.step, self.route_cursor, self.ray_origin = -1, 0, (0., 0.)
        self.hero_actor = self.carla_agent = self.carla_map = self.dense_route = None
        self.origin_time = self.junction_completion = self.last_observation = self.last_plan = None
        self._served_stops = set()

    def _props(self, world, ego, tf):
        actors = {a.id: a for a in world.get_actors() if a.id != ego.id
                  and (a.type_id.startswith(("vehicle.", "walker.")) or _prop_kind(a.type_id))
                  and tf.location.distance(a.get_location()) <= 50.}
        frame = SimpleNamespace(api=v6.carla, world=world, ego=ego, actors=actors, frame=self.step,
                                ray_origin=self.ray_origin, run=dict(rays=[]))
        props = []
        for actor in actors.values():
            kind = _prop_kind(actor.type_id)
            if not kind:
                continue
            forward = fixtures.project(tf, actor.get_location())[0] >= 0.
            if not _prop_visible(frame, actor, forward):
                continue
            track = v6._track(actor, tf, ego.bounding_box.location)
            props.append(ObstacleV7("prop-%d" % len(props), track.center_xy, kind, track.yaw_rad,
                                    track.length_m, track.width_m))
        return props

    def _navigation(self, tf, offset, route):
        # B0's own lookahead is capped at 30 m. Measure the longer V7 horizon
        # along the same dense route, including short links and bends.
        start = end = self.route_cursor
        distance = 0.
        while distance < 40. and end + 1 < len(self.dense_route):
            a, b = self.dense_route[end][0], self.dense_route[end + 1][0]
            distance += a.transform.location.distance(b.transform.location)
            end += 1
        waypoints = self.dense_route[start:end + 1]
        local = tuple(_local(tf, offset, wp) for wp, _ in waypoints)
        # The nearest sample is often behind the ego. Keep the route ordered
        # through turns, but never back up to that sample before advancing.
        first = next((i for i, p in enumerate(local) if p[0] >= 0.), 0)
        local = local[first:]
        far = tuple((x - offset.x, y - offset.y) for x, y in route if x > 1.5)
        option = waypoints[0][1]
        command = getattr(option, "value", option)
        nav = NavigationIntentV7(command if command in range(1, 7) else 4,
                                 (far or local)[-1], local)
        return nav, self.dense_route[max(0, start - 1):end + 1]

    def _build_observation(self, world, carla_map, ego, timestamp):
        if self.dense_route is None:
            self._init_route(world, carla_map, ego)
        tf, offset = ego.get_transform(), ego.bounding_box.location
        near, route = self._local_route(tf)
        state = v6._ego_state(ego, tf, near, route, False)
        self.ego_state = state
        speed = state["speed_mps"]
        tracks, candidates = self._visible(world, ego, tf)
        if self.origin_time is None:
            self.origin_time = timestamp
        frame = round((timestamp - self.origin_time) / fixtures.DT)
        self.decision_ns = frame * round(fixtures.DT * 1e9)
        step = fixtures.observable_step(self.decision_ns, state, route, candidates, lambda _: True)
        obstacles = [_obstacle(track, i) for i, track in enumerate(tracks)]
        obstacles.extend(self._props(world, ego, tf))

        self._plan_start = time.perf_counter()
        if sys.version_info >= (3, 10):
            step = v6.TrackSObservation.from_step(step)
            target = self.planner.target_speed(step)
        else:
            target = max(0., speed + fixtures._pid_errors_v44(step, self.planner.a_lat_max)[0])
        self.native = v6._executable(self.planner.propose(step))
        self.native_target = target
        nav, waypoints = self._navigation(tf, offset, route)
        path = _native_path(nav.navigation_waypoints_local, target)
        lines = list(_lane_map(tf, offset, waypoints))
        width = near.lane_width if near.lane_width > 0. else 3.5
        center = fixtures.transformed(v6.carla, tf, *fixtures.xyz(offset))
        lateral = fixtures.project(near.transform, center)[1]
        self.bounds = v6._drivable_bounds(near, width, lateral)
        for kind, distance in (("traffic_light_line", state["red_light_stop_dist_m"]),
                               ("stop_sign_line", self._stop_sign(near, tf, speed))):
            if distance is None:
                continue
            # CARLA reports zero at the line. V7 tests the forward half-plane.
            x = max(.01, distance)
            lines.append(MapPolylineV7(((x, -width / 2.), (x, width / 2.)), kind))
            if kind == "traffic_light_line":
                obstacles.append(ObstacleV7("signal", (x, 0.), "traffic_light"))
        yaw_rate = math.radians(ego.get_angular_velocity().z) if hasattr(ego, "get_angular_velocity") else 0.
        ticks = 1 if self.last_observation is None else frame - self.last_observation.capture_frame
        dt = ticks * fixtures.DT
        obstacles, lines = self.memory.update(obstacles, lines, speed, yaw_rate, dt)
        return ObservationV7(speed, path, nav, obstacles, lines, self.memory.progress_m,
                             self.memory.distance_m, capture_frame=frame)

    def run_step(self, input_data, timestamp):
        start = time.perf_counter()
        self.step += 1
        world = v6.CarlaDataProvider.get_world()
        if self.hero_actor is None:
            self.hero_actor = next((a for a in world.get_actors() if a.attributes.get("role_name") == "hero"), None)
            if self.hero_actor is None:
                raise RuntimeError("Bench2Drive hero actor is missing")
            self.carla_map = (v6.CarlaDataProvider.get_map() if hasattr(v6.CarlaDataProvider, "get_map")
                              else world.get_map())
        obs = self.last_observation = self._build_observation(world, self.carla_map, self.hero_actor, timestamp)
        observed = self.hero_actor.get_control() if hasattr(self.hero_actor, "get_control") else None
        # CARLA exposes the previous decision on the next 20 Hz frame.
        if (self.telemetry_steps and obs.capture_frame == self.telemetry_steps[-1]["decision_frame"] + 1
                and all(hasattr(observed, key) for key in v6._CONTROL_FIELDS)):
            self.telemetry_steps[-1]["u_observed_applied"] = v6._pedals(observed)
        plan = self.last_plan = self.maneuver_planner.plan(obs) if self.maneuver_planner else None
        applied = self.native
        if self.tracker:
            path, target = obs.navigation.navigation_waypoints_local, self.native_target
            self.tracker.maneuver_owner = plan.maneuver_owner if plan else "NATIVE"
            if plan and plan.maneuver != "native":
                path, target = plan.trajectory_xy, plan.target_speed_mps
            applied = v6._executable(self.tracker.track(path, obs.speed_mps, target))
        control = v6.carla.VehicleControl(**applied.to_dict())
        self.planner.apply_feedback(v6.Command(**applied.to_dict()))
        plan_ms = (time.perf_counter() - self._plan_start) * 1e3
        self.metric_info[self.step] = self.get_metric_info()
        row = dict(step=self.step, decision_ns=self.decision_ns, decision_frame=obs.capture_frame,
                   capture_frame=obs.capture_frame, measurement_age_s=0., speed_mps=obs.speed_mps,
                   accel_mps2=self.ego_state["accel_mps2"], speed_limit_mps=self.ego_state["speed_limit_mps"],
                   steer_actual=observed.steer if observed is not None else None, u_observed_applied=None,
                   progress_m=obs.progress_m, distance_m=obs.distance_m, drivable_bounds_m=self.bounds,
                   command_near=obs.navigation.command_near, local_command_xy=obs.navigation.local_command_xy,
                   navigation_waypoints_local=obs.navigation.navigation_waypoints_local,
                   native_trajectory_xy=obs.native_trajectory_xy.tolist(), native_target_speed_mps=self.native_target,
                   temporal_memory_digest=self.memory.temporal_memory_digest,
                   tracker_state=self.tracker.state if self.tracker else None,
                   u_native=self.native.to_dict(), u_issued=applied.to_dict(),
                   maneuver_id=plan.maneuver if plan else "native",
                   maneuver_owner=plan.maneuver_owner if plan else "NATIVE",
                   verified_return_or_abort=bool(plan and plan.verified_return_or_abort),
                   verified_progress_recovery=bool(plan and plan.verified_progress_recovery),
                   legal_hold=bool(plan.legal_hold if plan else build_corridor(obs).legal_hold),
                   crossing_actors_kinematics=[_kinematics(o) for o in obs.obstacles],
                   plan_ms=plan_ms, vram_peak_mb=0., worker_binding_digest=self.worker_binding_digest)
        if plan:
            row.update(contingencies=list(plan.contingencies), target_speed_mps=float(plan.target_speed_mps))
            if plan.maneuver != "native":
                row["trajectory_xy"] = plan.trajectory_xy.tolist()
        row["step_ms"] = (time.perf_counter() - start) * 1e3
        self.telemetry_steps.append(row)
        if self.step % 100 == 0:
            self._flush()
        return control

    def _flush(self):
        if self.metric_path:
            v6._write_json(self.metric_path, self.metric_info)
        if self.telemetry_path:
            plans = sorted(r["plan_ms"] for r in self.telemetry_steps)
            summary = dict(total_steps=len(plans),
                           p95_plan_ms=plans[math.ceil(.95 * len(plans)) - 1] if plans else None)
            v6._write_json(self.telemetry_path, dict(
                track="B2D-S", schema=SCHEMA_VERSION, arm_name=self.arm_name, save_name=self.save_name,
                config_digest=self.config_digest, worker_binding=self.binding,
                worker_binding_digest=self.worker_binding_digest, junction_completion=self.junction_completion,
                summary=summary, steps=self.telemetry_steps))
