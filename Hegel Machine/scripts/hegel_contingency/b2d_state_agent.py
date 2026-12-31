"""Bench2Drive observable-state (B2D-S) adapter for the Python 3.8 evaluator.

Launch leaderboard_evaluator.py with --track MAP. Only hc-ipc/1 observations
cross the policy boundary after reset. Actor IDs and metrics stay local.
"""
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "src"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SRC))
import run_carla_8fixtures as fixtures
from hegel_contingency.canonical import canonical_digest
from hegel_contingency.ipc_protocol import SCHEMA_VERSION, WorkerProcessClient, decode_msg, worker_environment

try:
    import carla
except ImportError:
    carla = None

try:
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider
except ImportError:
    CarlaDataProvider = None

try:
    from leaderboard.autoagents.autonomous_agent import AutonomousAgent, Track
except ImportError:  # Allow offline tests to supply a world and a metric collector.
    Track = SimpleNamespace(MAP="MAP")

    class AutonomousAgent:
        def set_global_plan(self, global_plan_gps, global_plan_world_coord):
            self._global_plan_world_coord = global_plan_world_coord

        def get_metric_info(self):
            raise RuntimeError("Bench2Drive AutonomousAgent is unavailable")

try:
    from agents.navigation.basic_agent import BasicAgent
    from agents.navigation.behavior_agent import BehaviorAgent
except ImportError:
    BasicAgent = BehaviorAgent = None

try:
    from agents.navigation.global_route_planner import GlobalRoutePlanner
    from networkx import NetworkXException
except ImportError:
    GlobalRoutePlanner = None
    NetworkXException = RuntimeError


WORKER_SCRIPT = SRC / "hegel_contingency" / "contingency_arms.py"
TREE_ARMS = ("empty_v3_T1", "V4.2", "V5_full")
HEGEL_ARMS = ("B0", "B0_emg", "B5") + TREE_ARMS
CARLA_ARMS = ("CARLA_BASIC", "CARLA_BEHAVIOR_NORMAL", "CARLA_BEHAVIOR_CAUTIOUS")
NATIVE_BACKEND = "c99_lattice_v1"


def get_entry_point():
    return "HegelB2DStateAgent"


def _spawn_worker(worker_python, script, require_native):
    # WorkerProcessClient calls worker_environment() itself. Limit the change
    # to Popen and retain the caller's cache directory and environment.
    previous = worker_environment()
    overrides = dict(HC_LATTICE_BACKEND=NATIVE_BACKEND, HC_REQUIRE_NATIVE_BACKEND="1")
    if not require_native:
        overrides = dict(HC_LATTICE_BACKEND="auto", HC_REQUIRE_NATIVE_BACKEND="0")
    os.environ.update(overrides)
    try:
        return WorkerProcessClient(worker_python, script)
    finally:
        for key in overrides:
            if key in previous:
                os.environ[key] = previous[key]
            else:
                os.environ.pop(key, None)


def _densify(carla_map, plan, spacing, planner=None):
    """Keep RoadOptions for the native CARLA agents and map geometry for Hegel."""
    if not plan:
        raise ValueError("missing Bench2Drive world route")
    errors = (NetworkXException, RuntimeError, IndexError, KeyError, ValueError, TypeError, AttributeError)
    if planner is None and GlobalRoutePlanner is not None:
        try:
            planner = GlobalRoutePlanner(carla_map, spacing)
        except errors:
            planner = None

    route = []

    def append(wp, option):
        if wp is None:
            return
        if route and wp.transform.location.distance(route[-1][0].transform.location) < .01:
            return
        route.append((wp, option))

    for (start, option), (end, _) in zip(plan, plan[1:]):
        a, b = start.location, end.location
        segment = None
        if planner is not None:
            try:
                segment = planner.trace_route(a, b)
            except errors:
                # A failed graph lookup on one link needn't discard the rest.
                pass
        if segment:
            for wp, direction in segment:
                append(wp, direction)
        else:
            count = max(1, math.ceil(a.distance(b) / spacing))
            for i in range(count):
                t = i / count
                loc = carla.Location(x=a.x + t * (b.x - a.x), y=a.y + t * (b.y - a.y),
                                     z=a.z + t * (b.z - a.z))
                append(carla_map.get_waypoint(loc), option)
    end, option = plan[-1]
    append(carla_map.get_waypoint(end.location), option)
    if not route:
        raise ValueError("no driving waypoints on Bench2Drive route")
    return route


def _speed_limit(ego):
    limit = ego.get_speed_limit()
    return (limit if limit > 0 else 50.) / 3.6


def _ego_state(ego, tf, near, route, include_lane_geometry):
    """Match Episode.observe, including its fixed curvature scale."""
    stop = None
    if ego.is_at_traffic_light() and ego.get_traffic_light_state() == carla.TrafficLightState.Red:
        stops = ego.get_traffic_light().get_stop_waypoints()
        stop = min((tf.location.distance(w.transform.location) for w in stops), default=0.)
    fwd = tf.get_forward_vector()
    acc = ego.get_acceleration()
    bend = 0.
    if len(route) >= 3:
        p, q, r = route[:3]
        a = math.atan2(q[1] - p[1], q[0] - p[0])
        b = math.atan2(r[1] - q[1], r[0] - q[0])
        bend = math.atan2(math.sin(b - a), math.cos(b - a)) / 5.
    state = dict(speed_mps=fixtures.speed(ego), accel_mps2=acc.x * fwd.x + acc.y * fwd.y,
                 yaw_rad=math.radians(tf.rotation.yaw),
                 lateral_offset_m=fixtures.project(near.transform, tf.location)[1],
                 speed_limit_mps=_speed_limit(ego), curvature_inv_m=bend, red_light_stop_dist_m=stop)
    if include_lane_geometry:
        width = float(near.lane_width)
        box = ego.bounding_box
        state.update(
            lane_width_m=width, left_boundary_m=-.5 * width, right_boundary_m=.5 * width,
            relative_heading_rad=math.radians(fixtures.angle_delta(tf.rotation.yaw, near.transform.rotation.yaw)),
            ego_half_length_m=float(box.extent.x), ego_half_width_m=float(box.extent.y),
            ego_box_offset_x_m=float(box.location.x), ego_box_offset_y_m=float(box.location.y),
            ego_box_yaw_rad=math.radians(float(box.rotation.yaw)), geometry_source="map",
            geometry_valid=bool(width > 0 and box.extent.x > 0 and box.extent.y > 0))
    return state


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    temporary.replace(path)


class HegelB2DStateAgent(AutonomousAgent):
    def set_global_plan(self, global_plan_gps, global_plan_world_coord):
        # The evaluator calls this before setup. Retain the original 1 m plan
        # for scoring only. The policy still gets the usual downsampled plan.
        self._metric_route = global_plan_world_coord
        super().set_global_plan(global_plan_gps, global_plan_world_coord)

    def setup(self, path_to_conf_file):
        self.track = Track.MAP
        self.metric_info = {}
        self.step = -1
        self.telemetry_steps = []
        self.worker = self.worker_ack = self.hero_actor = self.dense_route = None
        self.carla_agent = self.carla_map = self.origin_time = None
        self.junction_completion = None
        self.route_cursor = 0
        self.ray_origin = (0., 0.)
        self.metric_path = self.telemetry_path = None

        parts = path_to_conf_file.split("+")
        self.save_name = parts[-1] if len(parts) > 1 else time.strftime("%Y%m%d_%H%M%S")
        if not self.save_name or self.save_name in (".", "..") or Path(self.save_name).name != self.save_name:
            raise ValueError("invalid Bench2Drive save_name")
        config = decode_msg(Path(parts[0]).read_text(encoding="utf-8"))
        self.config_digest = canonical_digest(config)
        self.arm_name = config["arm_name"]
        if self.arm_name not in HEGEL_ARMS + CARLA_ARMS:
            raise ValueError("unknown B2D-S arm")
        self.include_lane_geometry = config.get("include_lane_geometry", self.arm_name in ("B0_emg",) + TREE_ARMS)
        self.use_raycast_visibility = config.get("use_raycast_visibility", True)
        if type(self.include_lane_geometry) is not bool or type(self.use_raycast_visibility) is not bool:
            raise ValueError("expected boolean lane geometry and raycast switches")
        self.max_actor_range_m = float(config.get("max_actor_range_m", 80.))
        self.route_sample_step_m = float(config.get("route_sample_step_m", 2.))
        self.target_speed_kph = float(config.get("target_speed_kph", 30.))
        for value in (self.max_actor_range_m, self.route_sample_step_m, self.target_speed_kph):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("range, route spacing and speed must be finite and positive")
        self.expected_settings_digest = None
        if self.arm_name in HEGEL_ARMS:
            self._reset_policy(config)
        if os.environ.get("SAVE_PATH"):
            self.metric_path = Path(os.environ["SAVE_PATH"]) / self.save_name / "metric_info.json"
        if config.get("telemetry_dir"):
            self.telemetry_path = Path(config["telemetry_dir"]) / (self.save_name + "_telemetry.json")

    def _reset_policy(self, config):
        if (not isinstance(config.get("worker_python"), str) or not config["worker_python"].strip()
                or not isinstance(config.get("policy_config"), dict)):
            raise ValueError("Hegel arms require worker_python and a policy_config object")
        policy = dict(config["policy_config"])
        # Keep adapter-side pins out of the frozen reset payload.
        checks = {}
        for key in ("expected_settings_digest", "expected_tree_sha256", "require_native_backend"):
            if key in policy and key in config and policy[key] != config[key]:
                raise ValueError("conflicting " + key)
            checks[key] = policy.pop(key, config.get(key, True if key == "require_native_backend" else None))
        require_native = checks["require_native_backend"]
        if type(require_native) is not bool:
            raise ValueError("require_native_backend must be boolean")
        self.expected_settings_digest = checks["expected_settings_digest"]
        arm = "HEGEL_TREE" if self.arm_name in TREE_ARMS else self.arm_name
        if policy.get("arm") != arm:
            raise ValueError("policy_config arm does not match arm_name")
        extended = arm == "HEGEL_TREE" or (arm == "B0" and config.get("instrument_all_scene_actors") is True)
        script = HERE / "run_carla_dev12_matrix.py" if extended else WORKER_SCRIPT
        worker = _spawn_worker(config["worker_python"], script, require_native)
        try:
            ack = worker.request(dict(cmd="reset", episode_id=self.save_name, mode="contingency", config=policy))
            if (ack.get("ok") is not True or ack.get("schema", SCHEMA_VERSION) != SCHEMA_VERSION
                    or ack.get("arm", arm) != arm):
                raise ValueError("worker reset rejected or incompatible")
            for field in ("settings_digest", "tree_sha256"):
                expected = checks["expected_" + field]
                if expected is not None and ack.get(field) != expected:
                    raise ValueError("worker reset " + field + " mismatch")
            backend = ack.get("native_backend")
            if require_native and (not isinstance(backend, dict) or backend.get("backend_id") != NATIVE_BACKEND):
                raise ValueError("worker reset native_backend mismatch")
        except BaseException:
            worker.close()
            raise
        self.worker, self.worker_ack = worker, ack

    def sensors(self):
        return [dict(type="sensor.speedometer", reading_frequency=20, id="speed")]

    def _init_route(self, world, carla_map, ego):
        if self.telemetry_path:
            # tools/ability_benchmark.py counts through the first junction
            # waypoint inclusively, then adds an eight-sample clearance.
            original = getattr(self, "_metric_route", ())
            for index, (tf, _) in enumerate(original, 1):
                if getattr(carla_map.get_waypoint(tf.location), "is_junction", False):
                    self.junction_completion = (index + 8) / len(original)
                    break
        planner = None
        if self.arm_name == "CARLA_BASIC":
            self.carla_agent = BasicAgent(ego, self.target_speed_kph)
        elif self.arm_name in CARLA_ARMS:
            behavior = "normal" if self.arm_name == "CARLA_BEHAVIOR_NORMAL" else "cautious"
            self.carla_agent = BehaviorAgent(ego, behavior=behavior)
            self.carla_agent.set_target_speed(self.target_speed_kph)
            # BehaviorAgent resets the local planner speed on every tick.
            self.carla_agent._behavior.max_speed = self.target_speed_kph
        if self.carla_agent is not None and self.route_sample_step_m == 2. and GlobalRoutePlanner is not None:
            planner = self.carla_agent.get_global_planner()
        self.dense_route = _densify(carla_map, self._global_plan_world_coord, self.route_sample_step_m, planner)
        if self.carla_agent is not None:
            self.carla_agent.set_global_plan(self.dense_route)
        elif self.use_raycast_visibility:
            self.ray_origin = fixtures.detect_largemap_ray_origin(carla, world, ego)

    def _local_route(self, tf):
        # Advance only within a short window so a later crossing cannot take
        # over the cursor. Use a longer window for the controller's lookahead.
        route = self.dense_route
        start = self.route_cursor
        end = min(len(route), start + 1 + math.ceil(10. / self.route_sample_step_m))
        self.route_cursor = min(range(start, end), key=lambda i: tf.location.distance(route[i][0].transform.location))
        near = route[self.route_cursor][0]
        end = self.route_cursor + 1 + math.ceil(35. / self.route_sample_step_m)
        points = [list(fixtures.project(tf, wp.transform.location)) for wp, _ in route[self.route_cursor:end]]
        forward = [p for p in points if 0. < p[0] <= 30.]
        if not forward:
            # Off-route or past the last sample. Preserve the bearing to the
            # nearest point ahead, or steer toward the remaining lateral error.
            remaining = (fixtures.project(tf, wp.transform.location) for wp, _ in route[self.route_cursor:])
            x, y = min((p for p in remaining if p[0] > 0.), key=lambda p: math.hypot(*p),
                       default=(2., points[0][1]))
            forward = [[min(x, 30.), y * min(1., 30. / x)]]
        return near, forward

    def _build_observation(self, world, carla_map, ego, timestamp):
        if self.dense_route is None:
            self._init_route(world, carla_map, ego)
        tf = ego.get_transform()
        near, route = self._local_route(tf)
        state = _ego_state(ego, tf, near, route, self.include_lane_geometry)
        actors = {a.id: a for a in world.get_actors()
                  if a.id != ego.id and a.type_id.startswith(("vehicle.", "walker."))
                  and tf.location.distance(a.get_location()) <= self.max_actor_range_m}
        # Use the exact fixture silhouette rays, NONE attribution, LargeMap
        # origin refresh and bumper gap. Discard raw ray logs after this frame.
        frame = SimpleNamespace(api=carla, world=world, ego=ego, actors=actors, frame=self.step,
                                ray_origin=self.ray_origin, run=dict(rays=[]))
        candidates, visible = [], set()
        for actor in actors.values():
            x, y = fixtures.project(tf, actor.get_location())
            if not self.use_raycast_visibility or fixtures.Episode.sight(frame, actor, x >= 0.):
                visible.add(actor.id)
            sector = "front" if x >= 0 else "rear"
            if abs(y) > max(2., abs(x)):
                sector = "side"
            if actor.type_id.startswith("walker."):
                kind = "pedestrian"
            else:
                kind = "occluder" if actor.bounding_box.extent.z >= 1. else "vehicle"
            track = dict(kind=kind, gap_m=max(0., fixtures.Episode.gap(frame, actor)),
                         lateral_m=y, speed_mps=fixtures.speed(actor))
            candidates.append((actor.id, sector, track))
        self.ray_origin = frame.ray_origin
        if self.origin_time is None:
            self.origin_time = timestamp
        # Quantize GameTime to the 20 Hz simulator clock. Frozen history
        # checks require exact 50,000,000 ns intervals even after float drift.
        ticks = round((timestamp - self.origin_time) / fixtures.DT)
        decision_ns = ticks * round(fixtures.DT * 1e9)
        return fixtures.observable_step(decision_ns, state, route, candidates, visible.__contains__)

    def run_step(self, input_data, timestamp):
        self.step += 1
        t0 = time.perf_counter()
        world = CarlaDataProvider.get_world()
        if self.hero_actor is None:
            self.hero_actor = next((a for a in world.get_actors() if a.attributes.get("role_name") == "hero"), None)
            if self.hero_actor is None:
                raise RuntimeError("Bench2Drive hero actor is missing")
            self.carla_map = (CarlaDataProvider.get_map() if hasattr(CarlaDataProvider, "get_map")
                              else world.get_map())
        ego = self.hero_actor
        offer = {}
        u_base = None
        override = False
        if self.arm_name in HEGEL_ARMS:
            obs = self._build_observation(world, self.carla_map, ego, timestamp)
            state = obs["ego"]
            plan_t0 = time.perf_counter()
            offer = self.worker.request(obs)
            plan_ms = (time.perf_counter() - plan_t0) * 1000.
            u = offer["u_selected"]
            self.worker.request(dict(cmd="feedback", applied=u))
            control = carla.VehicleControl(**u)
            u_base = offer.get("u_base", u)
            override = u != u_base
        else:
            if self.dense_route is None:
                self._init_route(world, self.carla_map, ego)
            state = dict(speed_mps=fixtures.speed(ego), speed_limit_mps=_speed_limit(ego))
            plan_t0 = time.perf_counter()
            control = self.carla_agent.run_step()
            plan_ms = (time.perf_counter() - plan_t0) * 1000.
        self.metric_info[self.step] = self.get_metric_info()
        self.telemetry_steps.append(dict(
            step=self.step, u_base=u_base, overlay_override=override,
            arbitration_reason=offer.get("arbitration_reason"), trigger_activate=offer.get("trigger_activate", False),
            emergency_active=offer.get("emergency_active", False), plan_ms=plan_ms,
            step_ms=(time.perf_counter() - t0) * 1000., speed_mps=state["speed_mps"],
            speed_limit_mps=state["speed_limit_mps"], throttle=control.throttle, brake=control.brake, steer=control.steer))
        if self.step % 100 == 0:
            self._flush()
        return control

    def _flush(self):
        if self.metric_path:
            _write_json(self.metric_path, self.metric_info)
        if self.telemetry_path:
            rows = self.telemetry_steps
            n = len(rows)
            plans = sorted(row["plan_ms"] for row in rows)
            overrides = sum(row["overlay_override"] for row in rows)
            summary = dict(
                total_steps=n, override_steps=overrides, override_rate=overrides / n if n else 0.,
                trigger_activate_steps=sum(row["trigger_activate"] for row in rows),
                emergency_active_steps=sum(row["emergency_active"] for row in rows),
                mean_plan_ms=math.fsum(plans) / n if n else None,
                p95_plan_ms=plans[math.ceil(.95 * n) - 1] if n else None,
                mean_step_ms=math.fsum(row["step_ms"] for row in rows) / n if n else None,
                mean_speed_mps=math.fsum(row["speed_mps"] for row in rows) / n if n else None,
                worker_ack=self.worker_ack)
            _write_json(self.telemetry_path, dict(
                track="B2D-S", arm_name=self.arm_name, save_name=self.save_name, config_digest=self.config_digest,
                expected_settings_digest=self.expected_settings_digest, worker_ack=self.worker_ack,
                junction_completion=self.junction_completion, summary=summary, steps=rows))

    def destroy(self):
        try:
            self._flush()
        finally:
            worker, self.worker = self.worker, None
            if worker is not None:
                worker.close()
