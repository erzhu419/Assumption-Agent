"""In-process B2D-S. Reuse the observable Track S B0 proposal on every arm.

The CARLA_BASIC comparator in b2d_state_agent uses BasicAgent's own actor
queries. B0 instead uses the ray-filtered TrackSPlanner, including its
feedback-only integration of the command actually sent to the vehicle.
"""
from dataclasses import asdict, replace
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))
from b2d_state_agent import (
    AutonomousAgent, CarlaDataProvider, HegelB2DStateAgent, Track, _ego_state,
    _write_json, carla, fixtures,
)
from b2d_v6_vad_agent import _CONTROL_FIELDS, _pedals, execution_row, telemetry_summary
from hegel_contingency.canonical import canonical_digest
from hegel_contingency.ipc_protocol import decode_msg
from hegel_contingency.v6 import (
    SCHEMA_VERSION, ControlCommand, DirectControlPreviewer, EgoStateV6, MapPolylineV6,
    ObservationV6, TrackV6, V6Controller,
)

if sys.version_info >= (3, 10):
    from hegel_contingency.track_s import Command, TrackSConfig, TrackSObservation, TrackSPlanner
else:
    # The evaluator's 3.8-compatible copy of the same seven-field command.
    from hegel_contingency.track_n_vad import Command


ARMS = (
    "B0", "B0_V6_emg", "B0_V6_viscap", "B0_V6_geom", "B0_V6_full",
    "B0_V6_full_fixed_delay", "B0_V6_full_shuffled",
    "B0_V6_full_sep", "B0_V6_geom_sep", "B0_V6_full_sep_fixed_delay", "B0_V6_full_sep_shuffled",
    "B0_V6_full_v62", "B0_V6_full_v62_no_clear", "B0_V6_full_v62_wlf_gate",
)


def get_entry_point():
    return "HegelB2DV6StateAgent"


class _TrackS38:
    """3.8 port of the two TrackSPlanner transitions using the fixture PID inputs."""

    def __init__(self, a_lat_max, ego_brake_mps2):
        self.a_lat_max, self.brake = a_lat_max, ego_brake_mps2
        self.memory = SimpleNamespace(
            speed_integral=0., prev_speed_error=0., steer_integral=0., prev_steer_error=0.,
            tick_count=0, last_applied=asdict(Command(0., 0., 0.)))
        self._pending = None

    @property
    def controller_memory_digest(self):
        return canonical_digest(vars(self.memory))

    def propose(self, step):
        if self._pending is not None:
            raise ValueError("missing Track S feedback")
        m = self.memory
        v, s, at_limit = fixtures._pid_errors_v44(step, self.a_lat_max)
        dv = (v - m.prev_speed_error) / fixtures.DT if m.tick_count else 0.
        ds = (s - m.prev_steer_error) / fixtures.DT if m.tick_count else 0.
        accel = .95 * v + .10 * m.speed_integral + .02 * dv
        if at_limit:
            accel = max(-1.6, accel)
        steer = s + .04 * m.steer_integral + .005 * ds
        base = Command(min(1., max(0., accel / 3.)), min(1., max(-1., steer)),
                       min(1., max(0., -accel / self.brake)))
        self._pending = v, s, base
        return base

    def apply_feedback(self, applied):
        if self._pending is None:
            raise ValueError("no outstanding Track S proposal")
        v, s, base = self._pending
        m = self.memory
        if (abs(base.throttle - applied.throttle) < 1e-6
                and abs(base.brake - applied.brake) < 1e-6
                and max(applied.throttle, applied.brake) < 1. and not applied.hand_brake):
            m.speed_integral = min(5., max(-5., m.speed_integral + fixtures.DT * v))
        if abs(base.steer - applied.steer) < 1e-6 and abs(applied.steer) < 1.:
            m.steer_integral = min(1., max(-1., m.steer_integral + fixtures.DT * s))
        m.prev_speed_error, m.prev_steer_error = v, s
        m.tick_count += 1
        m.last_applied = asdict(applied)
        self._pending = None


def _executable(command):
    # CARLA stores these properties as floats. Bind the rounded values before
    # rollout, so sending VehicleControl cannot change a verified component.
    u = carla.VehicleControl(throttle=command.throttle, brake=command.brake, steer=command.steer)
    return ControlCommand(u.throttle, u.brake, u.steer)


class _TrackSPreviewer(DirectControlPreviewer):
    def __init__(self, planner):
        super().__init__()
        self.planner = planner

    def _build(self, obs, v_cap, preventive):
        for action in super()._build(obs, v_cap, preventive):
            yield replace(action, command=_executable(action.command))

    def _apply(self, selected):
        self.planner.apply_feedback(Command(**selected.command.to_dict()))
        return selected.command


def _sight_v6(frame, actor, in_front):
    """Extend the fixture's semantic labels on the same first solid ray hits."""
    if fixtures.Episode.sight(frame, actor, in_front):
        return True
    if actor.type_id.startswith("walker."):
        names = ("Pedestrians",)
    elif actor.type_id.startswith("vehicle."):
        names = ("Car", "Truck", "Bus", "Vehicles", "Bicycle", "Motorcycle", "Rider")
    else:
        return False
    # Episode.sight records str(hit.label). Support both plain label names
    # and the installed CARLA enum's spelling without recasting the rays.
    labels = getattr(frame.api, "CityObjectLabel", None)
    accepted = set(names)
    for name in names:
        label = getattr(labels, name, None)
        if label is not None:
            accepted.add(str(label))
    for hit in frame.run["rays"][-1]["hits"]:
        if hit["ambiguous"] or hit["label"] not in accepted:
            continue
        x, y, z = hit["point"]
        if fixtures.inside(actor, frame.api.Location(x=x, y=y, z=z)):
            hit["visible"] = True
            return True
    return False


_TWO_WHEELER_IDS = (
    "vehicle.bh.crossbike", "vehicle.diamondback.century", "vehicle.gazelle.omafiets",
    "vehicle.harley-davidson.low_rider", "vehicle.kawasaki.ninja", "vehicle.vespa.zx125",
    "vehicle.yamaha.yzf",
)


def _track(actor, tf, offset):
    box, pose, velocity = actor.bounding_box, actor.get_transform(), actor.get_velocity()
    vx, vy = velocity.x, velocity.y
    yaw = math.radians(tf.rotation.yaw)
    c, s = math.cos(yaw), math.sin(yaw)
    center = fixtures.transformed(carla, pose, *fixtures.xyz(box.location))
    x, y = fixtures.project(tf, center)
    type_id, attrs = actor.type_id.lower(), getattr(actor, "attributes", {})
    kind = "vehicle"
    if type_id.startswith("walker."):
        kind = "pedestrian"
    elif (attrs.get("base_type") in ("bicycle", "motorcycle")
          or str(attrs.get("number_of_wheels")) == "2"
          or type_id in _TWO_WHEELER_IDS
          or any(name in type_id for name in ("bicycle", "motorcycle", "bike"))):
        kind = "cyclist"
    return TrackV6(
        center_xy=(x - offset.x, y - offset.y), classification=kind,
        yaw_rad=math.radians(fixtures.angle_delta(
            pose.rotation.yaw + box.rotation.yaw, tf.rotation.yaw)),
        length_m=2. * box.extent.x, width_m=2. * box.extent.y,
        velocity_xy=(c * vx + s * vy, c * vy - s * vx),
        occluder_capable=kind == "vehicle" and (box.extent.z >= 1. or box.extent.x >= 2.4))


def _has_lane_neighbors(wp):
    return carla is not None and hasattr(carla, "LaneType") and hasattr(wp, "get_left_lane")


def _driving_neighbor(wp, side):
    get_lane = getattr(wp, "get_left_lane" if side < 0 else "get_right_lane", None)
    neighbor = get_lane() if get_lane is not None else None
    if neighbor is not None and getattr(neighbor, "lane_type", None) == carla.LaneType.Driving:
        return neighbor
    return None


def _drivable_bounds(near, width, offset):
    def lane_key(wp):
        return (getattr(wp, "road_id", None), getattr(wp, "section_id", None),
                getattr(wp, "lane_id", id(wp)))

    def extent(side):
        reach = width / 2.
        if not _has_lane_neighbors(near):
            return reach
        wp, visited = near, {lane_key(near)}
        for _ in range(4):
            wp = _driving_neighbor(wp, side)
            if wp is None or wp.lane_width <= 0.:
                break
            key = lane_key(wp)
            if key in visited:
                break
            visited.add(key)
            reach += wp.lane_width
            # Across the OpenDRIVE centerline left/right flip. Include only
            # that first opposing lane and never follow its reversed links.
            if getattr(near, "lane_id", 0) * getattr(wp, "lane_id", 0) < 0:
                break
        return reach

    left, right = -extent(-1) - offset, extent(1) - offset
    if getattr(near, "is_junction", False):
        span = max(width, 6.)
        left, right = min(left, -span), max(right, span)
    return left, right


def _lane_lines(tf, offset, waypoints):
    """Project both edges of the densified CARLA lane in the ego box frame."""
    edges, classes, lines = ([], []), {}, []
    prev_xy = None
    prev_lane = None

    def flush_edges():
        for side, points in zip((-1, 1), edges):
            if len(points) >= 2:
                lines.append(MapPolylineV6(points, classes[side]))
            points.clear()

    for wp, _ in waypoints:
        if getattr(wp, "is_junction", False):
            flush_edges()
            prev_xy = prev_lane = None
            continue
        if wp.lane_width <= 0.:
            break
        x, y = fixtures.project(tf, wp.transform.location)
        angle = math.radians(wp.transform.rotation.yaw - tf.rotation.yaw)
        lane_id = getattr(wp, "lane_id", None)
        if prev_xy is not None:
            dx_w, dy_w = x - prev_xy[0], y - prev_xy[1]
            lat_jump = abs(dy_w * math.cos(angle) - dx_w * math.sin(angle))
            if (prev_lane is not None and lane_id is not None and lane_id != prev_lane and lat_jump > 0.8) or lat_jump > 1.5:
                flush_edges()
        prev_xy, prev_lane = (x, y), lane_id
        for side, attr, points in zip((-1, 1), ("left_lane_marking", "right_lane_marking"), edges):
            if _has_lane_neighbors(wp):
                divider = _driving_neighbor(wp, side) is not None
            else:
                marking = getattr(getattr(wp, attr, None), "type", None)
                divider = str(marking).split(".")[-1] in ("Broken", "NONE", "None")
            kind = "divider" if divider else "boundary"
            if points and classes[side] != kind:
                if len(points) >= 2:
                    lines.append(MapPolylineV6(points, classes[side]))
                del points[:-1]
            classes[side] = kind
            dy = side * wp.lane_width / 2.
            point = (x - offset.x - dy * math.sin(angle), y - offset.y + dy * math.cos(angle))
            # Collapse collinear samples to keep the swept boundary check small.
            if len(points) >= 2:
                (a, b), (u, v) = points[-2:]
                dx, dy = point[0] - u, point[1] - v
                if ((u-a)*dx + (v-b)*dy > 0 and abs((u-a)*dy - (v-b)*dx) < 1e-6):
                    points.pop()
            points.append(point)
    flush_edges()
    return tuple(lines)


class HegelB2DV6StateAgent(AutonomousAgent):
    # Keep the exact route cursor, junction scoring rule, densifier, LargeMap
    # ray origin and sensor declaration, without inheriting policy/IPC state.
    sensors = HegelB2DStateAgent.sensors
    _init_route = HegelB2DStateAgent._init_route
    _local_route = HegelB2DStateAgent._local_route

    def set_global_plan(self, global_plan_gps, global_plan_world_coord):
        self._metric_route = global_plan_world_coord
        super().set_global_plan(global_plan_gps, global_plan_world_coord)

    def setup(self, path_to_conf_file):
        parts = str(path_to_conf_file).split("+")
        self.save_name = parts[-1] if len(parts) > 1 else time.strftime("%Y%m%d_%H%M%S")
        if not self.save_name or self.save_name in (".", "..") or Path(self.save_name).name != self.save_name:
            raise ValueError("invalid Bench2Drive save_name")
        config = decode_msg(Path(parts[0]).read_text(encoding="utf-8"))
        self.config_digest = canonical_digest(config)
        self.arm_name = config["arm_name"]
        if self.arm_name not in ARMS or config.get("use_raycast_visibility", True) is not True:
            raise ValueError("expected a raycast-visible B2D-S V6 arm")
        self.track, self.use_raycast_visibility = Track.MAP, True
        self.max_actor_range_m = float(config.get("max_actor_range_m", 80.))
        self.route_sample_step_m = float(config.get("route_sample_step_m", 2.))
        policy = config.get("policy_config", {})
        limits = dict(a_lat_max=policy.get("a_lat_max", 2.5),
                      ego_brake_mps2=policy.get("ego_brake_mps2", 8.))
        for value in (self.max_actor_range_m, self.route_sample_step_m, *limits.values()):
            if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                raise ValueError("invalid route, range or planner limits")
        if sys.version_info >= (3, 10):
            self.planner = TrackSPlanner(TrackSConfig(**limits))
            self.planner.reset(self.save_name)
        else:
            self.planner = _TrackS38(**limits)
        self.previewer = _TrackSPreviewer(self.planner)
        if self.arm_name == "B0":
            if config.get("effective_controller_mode") is not None:
                raise ValueError("B0 cannot set effective_controller_mode")
            self.controller = None
        else:
            mode = config.get("effective_controller_mode", self.arm_name[len("B0_V6_"):])
            if not isinstance(mode, str) or not mode.strip():
                raise ValueError("expected a non-empty effective_controller_mode")
            self.controller = V6Controller(mode=mode, previewer=self.previewer)
        self.controller_binding = None if self.controller is None else self.controller.binding_metadata()
        self.metric_info, self.telemetry_steps = {}, []
        self.metric_path = self.telemetry_path = None
        if os.environ.get("SAVE_PATH"):
            self.metric_path = Path(os.environ["SAVE_PATH"]) / self.save_name / "metric_info.json"
        if config.get("telemetry_dir"):
            self.telemetry_path = Path(config["telemetry_dir"]) / (self.save_name + "_telemetry.json")
        self.step, self.route_cursor, self.ray_origin = -1, 0, (0., 0.)
        self.hero_actor = self.carla_agent = self.carla_map = self.dense_route = None
        self.origin_time = self.junction_completion = self.last_observation = self.last_receipt = None
        self._served_stops, self._history = set(), ()

    def _stop_sign(self, near, tf, speed):
        # OpenDRIVE sign 206. The waypoint query follows the current lane.
        if not hasattr(near, "get_landmarks_of_type"):
            return None
        x, _ = fixtures.project(tf, near.transform.location)
        signs = near.get_landmarks_of_type(35., "206", True)
        self._served_stops.intersection_update(sign.id for sign in signs)
        for sign in sorted(signs, key=lambda item: item.distance):
            distance = max(0., x + sign.distance)
            if sign.id in self._served_stops:
                continue
            if distance <= 2.5 and speed < .05:
                self._served_stops.add(sign.id)
            return distance
        return None

    def _visible(self, world, ego, tf):
        actors = {a.id: a for a in world.get_actors()
                  if a.id != ego.id and a.type_id.startswith(("vehicle.", "walker."))
                  and tf.location.distance(a.get_location()) <= self.max_actor_range_m}
        frame = SimpleNamespace(api=carla, world=world, ego=ego, actors=actors, frame=self.step,
                                ray_origin=self.ray_origin, run=dict(rays=[]))
        tracks, candidates = [], []
        for actor in actors.values():
            x, y = fixtures.project(tf, actor.get_location())
            if not _sight_v6(frame, actor, x >= 0.):
                continue
            tracks.append(_track(actor, tf, ego.bounding_box.location))
            sector = "side" if abs(y) > max(2., abs(x)) else ("front" if x >= 0 else "rear")
            kind = "pedestrian" if actor.type_id.startswith("walker.") else (
                "occluder" if actor.bounding_box.extent.z >= 1. else "vehicle")
            candidates.append((actor.id, sector, dict(
                kind=kind, gap_m=max(0., fixtures.Episode.gap(frame, actor)),
                lateral_m=y, speed_mps=fixtures.speed(actor))))
        self.ray_origin = frame.ray_origin
        # As for B0, simulator IDs have no place in a policy observation.
        tracks.sort(key=lambda t: (t.center_xy, t.yaw_rad, t.classification, t.velocity_xy))
        return tracks, candidates

    def _build_observation(self, world, carla_map, ego, timestamp):
        if self.dense_route is None:
            self._init_route(world, carla_map, ego)
        tf = ego.get_transform()
        near, route = self._local_route(tf)
        state = _ego_state(ego, tf, near, route, False)
        tracks, candidates = self._visible(world, ego, tf)
        if self.origin_time is None:
            self.origin_time = timestamp
        frame = round((timestamp - self.origin_time) / fixtures.DT)
        decision_ns = frame * round(fixtures.DT * 1e9)
        # _visible has already removed every actor without a positive ray hit.
        step = fixtures.observable_step(decision_ns, state, route, candidates, lambda _: True)
        self._plan_start = time.perf_counter()
        if sys.version_info >= (3, 10):
            step = TrackSObservation.from_step(step)
        digest = self.planner.controller_memory_digest
        native = _executable(self.planner.propose(step))
        box = ego.bounding_box
        center = fixtures.transformed(carla, tf, *fixtures.xyz(box.location))
        _, offset = fixtures.project(near.transform, center)
        width = float(near.lane_width) if near.lane_width > 0. else 3.5
        left, right = _drivable_bounds(near, width, offset)
        valid = near.lane_width > 0. and left < 0. < right
        yaw_rate = math.radians(ego.get_angular_velocity().z) if hasattr(ego, "get_angular_velocity") else 0.
        # Bench2Drive applies the result only after run_step returns. CARLA
        # 0.9.15 exposes it on the next tick, so attribute this reading to the
        # previous decision. Leave unmatched rows (including the last) null.
        observed = ego.get_control() if hasattr(ego, "get_control") else None
        if (self.telemetry_steps and frame == self.telemetry_steps[-1]["decision_frame"] + 1
                and all(hasattr(observed, k) for k in _CONTROL_FIELDS)):
            self.telemetry_steps[-1]["u_observed_applied"] = _pedals(observed)
        steer = observed.steer if observed is not None else 0.
        state_v6 = EgoStateV6(
            speed_mps=state["speed_mps"], accel_mps2=state["accel_mps2"], steer_actual=steer,
            yaw_rate_radps=yaw_rate, speed_limit_mps=state["speed_limit_mps"],
            length_m=2. * box.extent.x, width_m=2. * box.extent.y,
            red_light_stop_dist_m=state["red_light_stop_dist_m"],
            stop_sign_dist_m=self._stop_sign(near, tf, state["speed_mps"]),
            lane_width_m=width, left_boundary_m=left, right_boundary_m=right,
            geometry_source="map", geometry_valid=valid)
        end = self.route_cursor + 1 + math.ceil(35. / self.route_sample_step_m)
        waypoints = self.dense_route[max(0, self.route_cursor - 1):end]
        local_route = tuple((x - box.location.x, y - box.location.y) for x, y in route)
        far_route = tuple(p for p in local_route if math.hypot(p[0], p[1]) >= 1.5)
        return ObservationV6(
            capture_frame=frame, decision_frame=frame, decision_ns=decision_ns, ego=state_v6,
            native_command=native.as_tuple(), native_controller_state_digest=digest,
            applied_command_history=self._history, tracks=tracks,
            route_waypoints_local=far_route or local_route,
            map_polylines=_lane_lines(tf, box.location, waypoints))

    def run_step(self, input_data, timestamp):
        self.step += 1
        start = time.perf_counter()
        world = CarlaDataProvider.get_world()
        if self.hero_actor is None:
            self.hero_actor = next((a for a in world.get_actors() if a.attributes.get("role_name") == "hero"), None)
            if self.hero_actor is None:
                raise RuntimeError("Bench2Drive hero actor is missing")
            self.carla_map = (CarlaDataProvider.get_map() if hasattr(CarlaDataProvider, "get_map")
                              else world.get_map())
        obs = self.last_observation = self._build_observation(world, self.carla_map, self.hero_actor, timestamp)
        if self.controller is None:
            applied = ControlCommand(*obs.native_command)
            self.planner.apply_feedback(Command(**applied.to_dict()))
        else:
            self.last_receipt = self.controller.step(obs)
            applied = self.last_receipt.u_issued
        plan_ms = (time.perf_counter() - self._plan_start) * 1e3
        self._history = self._history[-6:] + (applied.as_tuple(),)
        control = carla.VehicleControl(**applied.to_dict())
        if (control.throttle, control.brake, control.steer) != applied.as_tuple():
            raise AssertionError("actuator changed verified command")
        self.metric_info[self.step] = self.get_metric_info()
        row = execution_row(self.last_receipt, control)
        row.update(step=self.step, decision_ns=obs.decision_ns, plan_ms=plan_ms,
                   capture_frame=obs.capture_frame, decision_frame=obs.decision_frame,
                   measurement_age_s=obs.measurement_age_s, map_geometry_valid=obs.ego.geometry_valid,
                   n_tracks=len(obs.tracks), n_occluder=sum(t.occluder_capable for t in obs.tracks),
                   speed_mps=obs.ego.speed_mps, speed_limit_mps=obs.ego.speed_limit_mps,
                   step_ms=(time.perf_counter() - start) * 1e3, **applied.to_dict())
        self.telemetry_steps.append(row)
        if self.step % 100 == 0:
            self._flush()
        return control

    def _flush(self):
        if self.metric_path:
            _write_json(self.metric_path, self.metric_info)
        if self.telemetry_path:
            _write_json(self.telemetry_path, dict(
                track="B2D-S", arm_name=self.arm_name, save_name=self.save_name,
                schema=SCHEMA_VERSION, config_digest=self.config_digest, worker_ack=None,
                controller_binding=self.controller_binding,
                junction_completion=self.junction_completion, summary=telemetry_summary(self.telemetry_steps),
                steps=self.telemetry_steps))

    def destroy(self):
        self._flush()
