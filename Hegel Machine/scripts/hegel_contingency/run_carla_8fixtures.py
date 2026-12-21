r"""Run F01-F08 on a dedicated, idle CARLA 0.9.15 server (Python 3.8).

Example from Hegel Machine, with binaries and output outside the checkout:
    python3.8 scripts/hegel_contingency/run_carla_8fixtures.py \
        --worker-python /path/to/python3.11 --out-json /tmp/fixtures.json

The evaluator owns the only tick clock. Only observable_step's output goes
to the policy. Frames and actor IDs in the report are evaluator-local.
"""
import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import sys
from threading import Condition
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from hegel_contingency.ipc_protocol import (
    SCHEMA_VERSION, WorkerProcessClient, encode_msg, make_step,
)


DT = .05
SEED = 419
SEDAN = "vehicle.tesla.model3"
VAN = "vehicle.mercedes.sprinter"
PERSON = "walker.pedestrian.0001"
CONTROL_FIELDS = ("throttle", "steer", "brake", "hand_brake", "reverse",
                  "manual_gear_shift", "gear")


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def xyz(vector):
    return vector.x, vector.y, vector.z


def speed(actor):
    return math.hypot(*xyz(actor.get_velocity()))


def command(vehicle):
    control = vehicle.get_control()
    return {key: getattr(control, key) for key in CONTROL_FIELDS}


def observable_step(decision_ns, ego, route, candidates, is_visible):
    """Strip simulator identity before hashing anything, including empty channels."""
    visible = {"front": [], "rear": [], "side": []}
    for actor_id, sector, track in candidates:
        if is_visible(actor_id):
            visible[sector].append(track)
    for tracks in visible.values():
        tracks.sort(key=encode_msg)
    # A 30 m visible occluder starts at the guard entry threshold.
    cues = [dict(kind="occluder", score=1. - .4 * track["gap_m"] / 30.)
            for track in visible["front"]
            if track.get("kind") == "occluder" and track["gap_m"] <= 30.]
    return make_step(decision_ns, ego, visible["front"], visible["rear"], visible["side"],
                     route, cues)


class CollisionLog:
    """3.8 counterpart of the frozen slots-based CollisionLog. Never read live kinematics here."""

    def __init__(self, run_id):
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("missing collision run ID")
        self.run_id = run_id
        self.events = []
        self.condition = Condition()

    def __call__(self, event):
        with self.condition:
            self.events.append(dict(run_id=self.run_id, frame=int(event.frame),
                                    timestamp=float(event.timestamp),
                                    actor_id=getattr(event.actor, "id", None),
                                    other_actor_id=getattr(event.other_actor, "id", None),
                                    normal_impulse=xyz(event.normal_impulse)))
            self.condition.notify_all()

    def drain(self):
        # No further ticks. Keep the subscription open through a quiet interval.
        with self.condition:
            deadline = time.monotonic() + 3.
            while self.condition.wait(timeout=.25):
                check(time.monotonic() < deadline, "collision stream did not quiesce")

    def snapshot(self):
        with self.condition:
            return list(self.events)


def stationary_chain(run):
    ids = run["actors"]

    def first_contact(name):
        frames = [e["frame"] for e in run["collisions"]
                  if e["actor_id"] == ids["ego"] and e["other_actor_id"] == ids[name]]
        check(frames, "missing raw ego/" + name + " collision")
        return min(frames)

    rear, front = first_contact("rear"), first_contact("lead")
    check(ids["lead"] != ids["rear"] and front >= rear, "wrong chain order or pair")
    prior = [a for s in run["snapshots"] if s["frame"] == rear - 1
             for a in s["actors"] if a["actor_id"] == ids["ego"]]
    check(len(prior) == 1, "missing unique frame preceding rear contact")
    v = math.hypot(*(prior[0][k] for k in ("vx", "vy", "vz")))
    check(v < .1, "pre-impact speed outside Bench2Drive's stopped-contact filter")
    return dict(rear_frame=rear, front_frame=front, pre_impact_speed_mps=v,
                speed_source="preceding_snapshot", would_drop=v < .1)


def project(origin, location):
    """Horizontal coordinates in a transform's forward/right basis."""
    yaw = math.radians(origin.rotation.yaw)
    dx, dy = location.x - origin.location.x, location.y - origin.location.y
    c, s = math.cos(yaw), math.sin(yaw)
    return c * dx + s * dy, c * dy - s * dx


def angle_delta(a, b):
    return (a - b + 180.) % 360. - 180.


def find_straight(road_map, occupied=()):
    """Search connected lanes, including straight continuations across junctions.

    Reserve 45 m behind ego and 80 m ahead. Prefer a paved neighbouring
    lane at the crossing and no junctions in the active part of the run.
    """
    best = None
    for start in road_map.generate_waypoints(5.):
        origin = start.transform
        heading = origin.rotation.yaw
        path = [start]
        drift = 0.
        for i in range(1, 26):
            choices = path[-1].next(5.)
            if not choices:
                break
            wp = min(choices, key=lambda w: abs(angle_delta(w.transform.rotation.yaw, heading)))
            tf = wp.transform
            along, across = project(origin, tf.location)
            drift = max(drift, abs(across))
            if (drift > .45 or abs(along - i * 5.) > .5 or abs(angle_delta(tf.rotation.pitch, 0)) > 2.
                    or abs(angle_delta(tf.rotation.yaw, heading)) > 1.5 or wp.lane_width < 2.8):
                break
            path.append(wp)
        if len(path) != 26:
            continue
        if any(-5. <= x <= 130. and abs(y) < 7.
               for x, y in (project(origin, p) for p in occupied)):
            continue
        for sign in (-1, 1):
            paved = 0
            for wp in path[13:17]:
                adj = wp.get_right_lane() if sign > 0 else wp.get_left_lane()
                if adj and str(adj.lane_type).lower() == "driving":
                    paved += 1
            score = (sum(w.is_junction for w in path[8:16]), -paved,
                     sum(w.is_junction for w in path), drift, start.road_id, start.s, sign)
            if best is None or score < best[0]:
                best = score, path, sign
    check(best is not None, "no connected straight driving segment of at least 120 m")
    return best[1:]


def transformed(api, transform, x, y, z):
    point = api.Location(x=x, y=y, z=z)
    transform.transform(point)
    return point


def inside(actor, point):
    # cast_ray supplies positions and semantic labels, not actor IDs.
    # Allow 0.35 m lateral margin so vehicle side mirrors (e.g. Sprinter) count as the hull.
    tf, box = actor.get_transform(), actor.bounding_box
    x, y = project(tf, point)
    return (abs(x - box.location.x) <= box.extent.x + .25
            and abs(y - box.location.y) <= box.extent.y + .35
            and abs(point.z - tf.location.z - box.location.z) <= box.extent.z + .25)


class Episode:
    def __init__(self, harness, run):
        self.api, self.world, self.run = harness.api, harness.world, run
        self.client = getattr(harness, "client", None)
        self.path, self.sign = harness.path, harness.sign
        self.worker_python = harness.args.worker_python
        self.actors = {}
        self.frame = None
        self.sensor = self.worker = self.tm = None
        self.log = CollisionLog(run["name"])
        self.blueprints = self.world.get_blueprint_library()

    def apply_controls(self, pairs):
        """Synchronously queue vehicle controls before the next server tick."""
        cmds = [self.api.command.ApplyVehicleControl(actor.id, ctrl) for actor, ctrl in pairs]
        if cmds:
            responses = self.client.apply_batch_sync(cmds, False)
            check(all(not r.error for r in responses), "apply_batch_sync failed")

    def spawn(self, role, model, x, y=0.):
        # Interpolate between the actual lane samples rather than assuming level asphalt.
        pos = 9. + x / 5.
        idx = int(pos)
        a, b = self.path[idx].transform, self.path[idx + 1].transform
        loc = transformed(self.api, a, (pos - idx) * 5., y, 0.)
        loc.z = a.location.z + (pos - idx) * (b.location.z - a.location.z) + (
            .95 if model == PERSON else .25)
        bp = self.blueprints.find(model)
        if bp.has_attribute("is_invincible"):
            bp.set_attribute("is_invincible", "false")
        actor = self.world.try_spawn_actor(bp, self.api.Transform(loc, a.rotation))
        check(actor is not None, "blocked spawn for " + role)
        self.actors[role] = actor
        self.run["actors"][role] = actor.id
        self.run["models"][role] = model
        if role == "ego":
            self.ego = actor
            self.sensor = self.world.spawn_actor(self.blueprints.find("sensor.other.collision"),
                                                 self.api.Transform(), attach_to=actor)
            self.sensor.listen(self.log)
        if model != PERSON:
            self.apply_controls([(actor, self.api.VehicleControl(hand_brake=True, brake=1.))])
        return actor

    def tick(self, controls=()):
        if controls:
            cmds = [self.api.command.ApplyVehicleControl(actor.id, ctrl) for actor, ctrl in controls]
            responses = self.client.apply_batch_sync(cmds, True)
            check(all(not r.error for r in responses), "apply_batch_sync tick failed")
            snapshot = self.world.get_snapshot()
            frame = snapshot.frame
        else:
            frame = self.world.tick()
            snapshot = self.world.get_snapshot()
        check(frame == snapshot.frame, "lost ownership of world tick")
        check(self.frame is None or frame == self.frame + 1, "skipped simulation frame")
        check(abs(snapshot.timestamp.delta_seconds - DT) < 1e-6, "unexpected simulation step")
        rows = []
        for role, actor in self.actors.items():
            sample = snapshot.find(actor.id)
            check(sample is not None, "actor missing from snapshot: " + role)
            tf, vel = sample.get_transform(), sample.get_velocity()
            row = dict(frame=frame, actor_id=actor.id, x=tf.location.x, y=tf.location.y,
                       z=tf.location.z, vx=vel.x, vy=vel.y, vz=vel.z, yaw=tf.rotation.yaw,
                       pitch=tf.rotation.pitch, roll=tf.rotation.roll,
                       angular_velocity=xyz(sample.get_angular_velocity()),
                       extent=xyz(actor.bounding_box.extent), box_offset=xyz(actor.bounding_box.location))
            if role == "pedestrian":
                control = actor.get_control()
                row["command"] = dict(speed=control.speed, direction=xyz(control.direction),
                                      jump=control.jump)
            else:
                row["command"] = command(actor)
            rows.append(row)
        self.run["snapshots"].append(dict(frame=frame, timestamp=snapshot.timestamp.elapsed_seconds,
                                          actors=rows))
        self.frame = frame
        return frame

    def settle(self, initial_speed=0.):
        for _ in range(24):
            self.tick()
        check(speed(self.ego) < .05, "ego failed to settle")
        if initial_speed:
            moving = [a for role, a in self.actors.items() if role in ("ego", "rear")]
            # Allow the wheels to spin up before measuring the initial condition.
            for _ in range(3):
                for actor in moving:
                    self.launch(actor, initial_speed)
                self.tick([(actor, self.api.VehicleControl()) for actor in moving])

    def launch(self, vehicle, velocity):
        vehicle.set_target_velocity(vehicle.get_transform().get_forward_vector() * velocity)

    def walk(self):
        direction = self.path[9].transform.get_right_vector() * -self.sign
        self.actors["pedestrian"].apply_control(self.api.WalkerControl(direction=direction, speed=2.2))

    def policy(self, mode):
        self.worker = WorkerProcessClient(self.worker_python)
        self.run["mode"] = mode
        ack = self.worker.request(dict(cmd="reset", episode_id="episode", mode=mode, config={}))
        check(ack["schema"] == SCHEMA_VERSION, "incompatible worker protocol")
        self.origin_frame = self.frame

    def sight(self, actor, forward):
        """Sample the centre and silhouette of the walker from the forward camera.

        Each ray needs a positive first hit. Never treat absence of a return as
        proof of visibility or proof of occlusion by the van.
        """
        ego_box = self.ego.bounding_box
        camera_x = ego_box.location.x + (ego_box.extent.x + .1) * (1 if forward else -1)
        origin = transformed(self.api, self.ego.get_transform(), camera_x, 0., 1.35)
        box = actor.bounding_box
        offsets = [(0., 0., 0.)]
        if actor.type_id.startswith("walker."):
            offsets += [(-.45, 0., 0.), (.45, 0., 0.), (0., -.45, 0.), (0., .45, 0.),
                        (0., 0., .75), (0., 0., -.55)]
        hits = []
        for dx, dy, dz in offsets:
            target = transformed(self.api, actor.get_transform(), box.location.x + dx * box.extent.x,
                                 box.location.y + dy * box.extent.y,
                                 box.location.z + dz * box.extent.z)
            # Extend 0.35 m past target so silhouette rays intersecting the actor surface
            # do not stop short in front of a curved torso mesh.
            dist = origin.distance(target)
            if dist > 1e-6:
                scale = (dist + .35) / dist
                ray_end = self.api.Location(
                    x=origin.x + (target.x - origin.x) * scale,
                    y=origin.y + (target.y - origin.y) * scale,
                    z=origin.z + (target.z - origin.z) * scale,
                )
            else:
                ray_end = target
            points = self.world.cast_ray(origin, ray_end)
            # CARLA 0.9.15 cast_ray includes invisible trigger/nav volumes tagged NONE.
            solid = [p for p in points if str(p.label) != "NONE"]
            first = min(solid, key=lambda p: origin.distance(p.location), default=None)
            hit = None if first is None else first.location
            blocker = self.actors.get("van")
            hits.append(dict(target=xyz(target), point=None if hit is None else xyz(hit),
                             label=None if first is None else str(first.label),
                             visible=hit is not None and inside(actor, hit),
                             van_hit=hit is not None and blocker is not None and inside(blocker, hit)))
        self.run["rays"].append(dict(frame=self.frame, actor_id=actor.id,
                                     origin=xyz(origin), hits=hits))
        return any(h["visible"] for h in hits)

    def gap(self, actor):
        tf, box, other = self.ego.get_transform(), self.ego.bounding_box, actor.bounding_box
        x, _ = project(tf, actor.get_location())
        return abs(x + other.location.x - box.location.x) - box.extent.x - other.extent.x

    def observe(self):
        ego = self.ego
        tf = ego.get_transform()
        near = min(self.path, key=lambda wp: tf.location.distance(wp.transform.location))
        route = [list(project(tf, wp.transform.location)) for wp in self.path]
        route = [p for p in route if 0. < p[0] <= 30.]
        check(route, "ego left sampled route")
        stop = None
        if ego.is_at_traffic_light() and ego.get_traffic_light_state() == self.api.TrafficLightState.Red:
            stops = ego.get_traffic_light().get_stop_waypoints()
            stop = min((tf.location.distance(w.transform.location) for w in stops), default=0.)
        fwd = tf.get_forward_vector()
        acc = ego.get_acceleration()
        limit = ego.get_speed_limit()
        bend = 0.
        if len(route) >= 3:
            p, q, r = route[:3]
            a = math.atan2(q[1] - p[1], q[0] - p[0])
            b = math.atan2(r[1] - q[1], r[0] - q[0])
            bend = math.atan2(math.sin(b - a), math.cos(b - a)) / 5.
        state = dict(speed_mps=speed(ego), accel_mps2=acc.x * fwd.x + acc.y * fwd.y,
                     yaw_rad=math.radians(tf.rotation.yaw),
                     lateral_offset_m=project(near.transform, tf.location)[1],
                     speed_limit_mps=(limit if limit > 0 else 50.) / 3.6,
                     curvature_inv_m=bend, red_light_stop_dist_m=stop)
        candidates, visible = [], set()
        for actor in self.actors.values():
            if actor is ego:
                continue
            x, y = project(tf, actor.get_location())
            if self.sight(actor, x >= 0.):
                visible.add(actor.id)
            sector = "front" if x >= 0 else "rear"
            if abs(y) > max(2., abs(x)):
                sector = "side"
            # Class is determined by observable shape, never the scripted role.
            if actor.type_id.startswith("walker."):
                kind = "pedestrian"
            else:
                kind = "occluder" if actor.bounding_box.extent.z >= 1. else "vehicle"
            track = dict(kind=kind, gap_m=max(0., self.gap(actor)), lateral_m=y, speed_mps=speed(actor))
            candidates.append((actor.id, sector, track))
        step = observable_step((self.frame - self.origin_frame) * round(DT * 1e9), state, route,
                               candidates, visible.__contains__)
        return step, visible

    def drive(self, step=None):
        if step is None:
            step, _ = self.observe()
        frame = self.frame
        start = time.monotonic_ns()
        offer = self.worker.request(step)
        latency = time.monotonic_ns() - start
        self.tick([(self.ego, self.api.VehicleControl(**offer["u_selected"]))])
        actual = command(self.ego)
        final = self.worker.request(dict(cmd="feedback", applied=actual))
        check(encode_msg(final["u_applied"]) == encode_msg(actual), "worker feedback mismatch")
        self.run["decisions"].append(dict(frame=frame, applied_frame=self.frame, observation=step,
                                          policy_ns=latency, offered_trace=offer["trace_digest"],
                                          receipt=final))
        return final

    def close(self):
        # Attempt every cleanup even when a sensor or an individual actor has failed.
        failures = []

        def attempt(fn):
            try:
                if fn() is False:
                    failures.append("actor destruction returned false")
            except Exception as exc:
                failures.append(str(exc))

        if self.sensor is not None:
            attempt(self.log.drain)
            attempt(self.sensor.stop)
            attempt(self.sensor.destroy)
        self.run["collisions"] = self.log.snapshot()
        if self.tm is not None:
            attempt(lambda: self.actors["rear"].set_autopilot(False, self.tm.get_port()))
            attempt(lambda: self.tm.set_synchronous_mode(False))
        for actor in reversed(list(self.actors.values())):
            attempt(actor.destroy)
        if self.worker is not None:
            attempt(self.worker.close)
        check(not failures, "cleanup failed: " + ", ".join(failures))


class Harness:
    def __init__(self, api, args, report):
        self.api, self.args = api, args
        self.client = api.Client(args.host, args.port)
        self.client.set_timeout(20.)
        report["client_version"] = self.client.get_client_version()
        report["server_version"] = self.client.get_server_version()
        for key in ("client_version", "server_version"):
            check(report[key].split("-")[0] == "0.9.15", "expected CARLA 0.9.15 " + key)
        self.world = self.client.get_world()
        road_map = self.world.get_map()
        occupied = [a.get_location() for a in self.world.get_actors()
                    if a.type_id.startswith(("vehicle.", "walker."))]
        self.path, self.sign = find_straight(road_map, occupied)
        report.update(map=road_map.name, side_sign=self.sign,
                      route=[xyz(w.transform.location) for w in self.path])

    @contextmanager
    def episode(self, name):
        run = dict(name=name, actors={}, models={}, snapshots=[], collisions=[], rays=[], decisions=[])
        self.runs.append(run)
        previous = self.world.get_settings()
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = DT
        settings.substepping = True
        settings.max_substep_delta_time = .01
        settings.max_substeps = 10
        try:
            self.world.apply_settings(settings)
            self.world.set_pedestrians_seed(SEED)
            ep = Episode(self, run)
            try:
                ep.spawn("ego", SEDAN, 0.)
                yield ep
            finally:
                ep.close()
        finally:
            self.world.apply_settings(previous)


def f01(h):
    with h.episode("stationary_chain") as e:
        e.spawn("lead", SEDAN, 5.1)
        rear = e.spawn("rear", "vehicle.carlamotors.carlacola", -14.)
        e.settle()
        # Release ego parking/service brake into neutral coast (still 0.00 m/s < 0.1 m/s
        # pre-impact on flat road) so UE4 PhysX allows rear impact to push ego into lead.
        e.tick([(e.ego, e.api.VehicleControl(hand_brake=False, brake=0., throttle=0.)),
                (rear, e.api.VehicleControl(hand_brake=False, brake=0., throttle=1.))])
        e.run["stationary_speed_mps"] = speed(e.ego)
        check(speed(e.ego) < .05, "ego moving before impact")
        check(speed(e.actors["lead"]) < .05, "lead vehicle was moving before impact")
        e.launch(rear, 18.)
        for _ in range(60):
            e.tick([(e.ego, e.api.VehicleControl(hand_brake=False, brake=0., throttle=0.)),
                    (rear, e.api.VehicleControl(hand_brake=False, brake=0., throttle=1.))])
    return stationary_chain(e.run)


def compare_prefix(a, b, count):
    check(0 < count <= min(len(a["decisions"]), len(b["decisions"])), "missing prefix")
    for i in range(count):
        left, right = a["decisions"][i], b["decisions"][i]
        for key in ("observation", "receipt"):
            # Compare canonical wire bytes, including signed zeros and post-feedback memory.
            check(encode_msg(left[key]) == encode_msg(right[key]),
                  "different %s at tick %d" % (key, i))


def f02(h):
    trajectories = []
    for mode in ("base", "disabled_wrapper"):
        with h.episode(mode) as e:
            e.settle()
            e.policy(mode)
            positions = []
            for _ in range(40):
                e.drive()
                positions.append(xyz(e.ego.get_location()))
            trajectories.append(positions)
    compare_prefix(*h.runs, 40)
    error = max(math.dist(p, q) for p, q in zip(*trajectories))
    check(error < 1e-4, "disabled wrapper changed ego trajectory")
    check(math.dist(trajectories[0][0], trajectories[0][-1]) > 1., "no ego motion")
    return dict(ticks=40, max_pose_error_m=error)


def f03(h):
    for changed in (False, True):
        with h.episode("mutated" if changed else "original") as e:
            e.run["manifest"] = dict(suffix_ticks=5 if changed else 1,
                                     terminal_label="mutated" if changed else "original")
            e.settle()
            e.policy("contingency")
            for _ in range(25):
                e.drive()
            if changed:
                # Issue the next decision from the last complete frame. The
                # spawned actor enters the snapshot only on the following tick.
                step, _ = e.observe()
                e.spawn("lead", SEDAN, 26.)
                e.drive(step)
            while len(e.run["decisions"]) < 25 + e.run["manifest"]["suffix_ticks"]:
                e.drive()
            if changed:
                check(e.run["decisions"][-1]["observation"]["visible_front_tracks"],
                      "suffix actor never became observable")
    compare_prefix(*h.runs, 25)
    return dict(identical_prefix_ticks=25)


def setup_hazard(e, rear_gap):
    e.spawn("van", VAN, 27., e.sign * 3.5)
    if rear_gap is not None:
        # Identical sedans, so their local bounding-box offsets cancel.
        e.spawn("rear", SEDAN, -rear_gap - 2 * e.ego.bounding_box.extent.x)
    e.settle(12.)
    e.policy("contingency")
    step, _ = e.observe()
    check(step["front_cues"], "no visible front cue")
    check(abs(step["ego"]["speed_mps"] - 12.) < .5, "ego launch speed out of range")
    if rear_gap is not None:
        tracks = step["visible_rear_tracks"]
        check(len(tracks) == 1 and abs(tracks[0]["gap_m"] - rear_gap) < .5
              and abs(tracks[0]["speed_mps"] - step["ego"]["speed_mps"]) < .5,
              "follower not visible at specified gap and speed")
    return step


def compare_rear_twins(runs):
    def without_rear(step):
        other = dict(step)
        del other["visible_rear_tracks"]
        other["packets"] = [p for p in step["packets"] if p["sensor"] != "rear"]
        return encode_msg(other)

    left, right = [run["decisions"][0] for run in runs]
    check(without_rear(left["observation"]) == without_rear(right["observation"]),
          "non-rear input changed under substitution")
    a, b = left["receipt"], right["receipt"]
    check(a["front_prior_score"].hex() == b["front_prior_score"].hex(), "rear leaked into prior")
    for key in ("u_base", "u_proposed"):
        check(encode_msg(a[key]) == encode_msg(b[key]), "rear changed " + key)
    return a, b


def f04(h):
    for gap in (None, 8.):
        with h.episode("clear" if gap is None else "tailgater") as e:
            e.drive(setup_hazard(e, gap))
    a, b = compare_rear_twins(h.runs)
    check(a["rear_feasible"] and not b["rear_feasible"], "rear constraint failed to bind")
    check(b["arbitration_reason"] == "rear_gap_reject", "missing rear veto")
    check(a["u_applied"]["brake"] > b["u_applied"]["brake"], "no adaptation to rear risk")
    return dict(front_prior_score=a["front_prior_score"], rear_min_gap_m=b["rear_min_gap_m"])


def crossing(e, distance, present=True):
    e.spawn("van", VAN, distance - 4.5, e.sign * 3.5)
    if present:
        return e.spawn("pedestrian", PERSON, distance, e.sign * 3.5)


def f05(h):
    reveal = None
    for present in (True, False):
        with h.episode("present" if present else "absent") as e:
            walker = crossing(e, 29., present)
            e.settle()
            e.policy("base")
            for i in range(60 if present else reveal + 1):
                step, visible = e.observe()
                if present:
                    check(e.actors["van"].id in visible, "van not visible")
                    if walker.id in visible:
                        reveal = i
                        e.run["first_los_frame"] = e.frame
                    else:
                        rays = e.run["rays"][-1]
                        if i <= 10:
                            check(rays["actor_id"] == walker.id and all(p["van_hit"] for p in rays["hits"]),
                                  "missing positive full-van occlusion proof during stationary hidden prefix")
                        else:
                            check(rays["actor_id"] == walker.id and rays["hits"][0]["van_hit"],
                                  "missing center-torso van occlusion proof before reveal")
                    if i >= 10:
                        e.walk()
                e.drive(step)
                if present and reveal is not None:
                    break
            check(reveal is not None and reveal > 0, "need both occluded and revealed frames")
    compare_prefix(*h.runs, reveal)
    fronts = [run["decisions"][reveal]["observation"]["visible_front_tracks"] for run in h.runs]
    check(fronts[0] != fronts[1], "walker sighting did not change the front channel")
    return dict(identical_prefix_ticks=reveal, first_los_frame=h.runs[0]["first_los_frame"])


def f06(h):
    timelines = {}
    for clock in ("native_distance", "fixed_time"):
        with h.episode(clock) as e:
            walker = crossing(e, 35.)
            e.settle(7.)
            e.policy("base")
            timeline = dict(construction_frame=e.run["snapshots"][0]["frame"],
                            origin_frame=e.frame, launch_frame=None, first_los_frame=None,
                            first_actuation_frame=None, clearance_frame=None,
                            skipped=False, timeout=False)
            e.run["timeline"] = timelines[clock] = timeline
            for _ in range(180):
                step, visible = e.observe()
                longitudinal, lateral = project(e.path[9].transform, walker.get_location())
                distance = longitudinal - project(e.path[9].transform, e.ego.get_location())[0]
                if clock == "native_distance":
                    trigger = distance < 22.
                else:
                    trigger = e.frame - e.origin_frame == 30
                if timeline["launch_frame"] is None and trigger:
                    timeline.update(launch_frame=e.frame, launch_distance_m=distance)
                if timeline["launch_frame"] is not None:
                    e.walk()
                if walker.id in visible and timeline["first_los_frame"] is None:
                    timeline["first_los_frame"] = e.frame
                if e.sign * lateral < -e.path[9].lane_width / 2. - walker.bounding_box.extent.y:
                    timeline["clearance_frame"] = e.frame
                    break
                crossing_lane = any(t["kind"] == "pedestrian" and abs(t["lateral_m"]) <= 2.
                                    for t in step["visible_front_tracks"])
                prior_brake = command(e.ego)["brake"]
                actual = e.drive(step)["u_applied"]
                if (crossing_lane and timeline["first_actuation_frame"] is None
                        and actual["brake"] > prior_brake):
                    timeline["first_actuation_frame"] = e.frame
            timeline["timeout"] = timeline["clearance_frame"] is None
            timeline["skipped"] = timeline["launch_frame"] is None or timeline["first_los_frame"] is None
    verify_timelines(timelines)
    return timelines


def verify_timelines(timelines):
    for clock in ("native_distance", "fixed_time"):
        t = timelines[clock]
        frames = [t[k] for k in ("construction_frame", "origin_frame", "launch_frame",
                                  "first_los_frame", "first_actuation_frame", "clearance_frame")]
        check(not t["skipped"] and not t["timeout"] and all(type(f) is int and f >= 0 for f in frames)
              and frames == sorted(frames), "invalid or incomplete timeline for " + clock)
        if clock == "native_distance":
            check(0. < t["launch_distance_m"] < 22., "invalid distance trigger")
        else:
            check(t["launch_frame"] - t["origin_frame"] == round(1.5 / DT), "invalid time trigger")


def f07(h):
    with h.episode("traffic_manager_pulse") as e:
        rear = e.spawn("rear", SEDAN, -10. - 2 * e.ego.bounding_box.extent.x)
        e.settle(7.)
        e.tm = h.client.get_trafficmanager(h.args.tm_port)
        e.tm.set_synchronous_mode(True)
        e.tm.set_random_device_seed(SEED)
        rear.set_autopilot(True, h.args.tm_port)
        e.tm.auto_lane_change(rear, False)
        e.tm.ignore_lights_percentage(rear, 100.)
        e.tm.distance_to_leading_vehicle(rear, 6.)
        e.tm.set_desired_speed(rear, 8. * 3.6)
        history = e.run["pulse"] = []
        for i in range(-40, 30):
            v = speed(rear)
            if i < 0:
                e.launch(e.ego, 7.)
                e.tick([(e.ego, e.api.VehicleControl())])
            else:
                e.tick([(e.ego, e.api.VehicleControl(brake=.65))])
            history.append(dict(tick=i, frame=e.frame, gap_m=e.gap(rear), speed_mps=speed(rear),
                                decel_mps2=(v - speed(rear)) / DT, brake=command(rear)["brake"],
                                ego_brake=command(e.ego)["brake"]))
    check(not e.run["collisions"], "contact during follower calibration")
    return measure_pulse(history)


def measure_pulse(history):
    check([r["tick"] for r in history] == list(range(-40, 30)), "incomplete pulse history")
    check(all(abs(row["ego_brake"] - .65) < 1e-5 for row in history[40:]), "pulse not applied")
    check(history[39]["speed_mps"] > 2., "follower did not reach cruise")
    check(history[39]["decel_mps2"] <= .5, "follower already braking before pulse")
    responses = [row for row in history[40:] if row["decel_mps2"] > .5]
    check(responses and any(row["brake"] > 0. for row in responses), "no measured follower braking")
    ticks = responses[0]["tick"] + 1
    return dict(reaction_ticks=ticks, rho_f_est=ticks * DT,
                b_f_est=max(row["decel_mps2"] for row in responses))


def f08(h):
    results = {}
    for gap in (10., 35.):
        name = "tight" if gap == 10. else "loose"
        with h.episode(name) as e:
            step = setup_hazard(e, gap)
            follower = e.actors["rear"]
            initial_v = speed(follower)
            braking_at = None
            measured = []
            follower_speed = []
            # Scripted follower coasts until one second after *executed* ego
            # braking, then follows a 4 m/s^2 speed ramp through its stop.
            for i in range(90):
                if i >= 20 and braking_at is None:
                    past = e.run["decisions"][i - 20]["receipt"]["u_applied"]
                    if past["brake"] > 0.:
                        braking_at = i
                elapsed = 0 if braking_at is None else (i - braking_at + 1) * DT
                e.launch(follower, max(0., initial_v - 4. * elapsed))
                e.drive(step if i == 0 else None)
                measured.append(e.gap(follower))
                follower_speed.append(speed(follower))
            first = e.run["decisions"][0]["receipt"]
            results[name] = dict(predicted_min_gap_m=first["rear_min_gap_m"],
                                 measured_min_gap_m=min(measured), follower_brake_tick=braking_at,
                                 rear_feasible=first["rear_feasible"], applied_brake=first["u_applied"]["brake"])
        check(first["rear_feasible"] == (name == "loose"), "incorrect rear decision for " + name)
        if name == "tight":
            check(first["arbitration_reason"] == "rear_gap_reject" and
                  first["u_applied"]["brake"] < first["u_proposed"]["brake"],
                  "sharp braking was not vetoed")
        else:
            check(first["u_applied"]["brake"] > 0. and first["arbitration_reason"] == "preventive_braking",
                  "no preventive braking for loose follower")
            check(braking_at == 20 and abs(follower_speed[19] - initial_v) < .5
                  and follower_speed[-1] < .5, "follower did not execute delayed stop")
        check(min(measured) > 0. and not e.run["collisions"], "contact in " + name)
    compare_rear_twins(h.runs)
    return results


FIXTURES = (f01, f02, f03, f04, f05, f06, f07, f08)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=20000)
    parser.add_argument("--tm-port", type=int, default=8000)
    parser.add_argument("--worker-python", required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()
    report = dict(schema=SCHEMA_VERSION, fixed_delta_seconds=DT, seed=SEED, fixtures={},
                  worker_python=args.worker_python, evaluator_python=sys.version, passed=False)
    try:
        import carla

        harness = Harness(carla, args, report)
        for fixture in FIXTURES:
            name = fixture.__name__.upper()
            harness.runs = []
            item = dict(status="FAIL", runs=harness.runs)
            report["fixtures"][name] = item
            try:
                item["result"] = fixture(harness)
                item["status"] = "PASS"
            except Exception as exc:
                item["error"] = "%s: %s" % (type(exc).__name__, exc)
            print(name, item["status"], item.get("error", ""), flush=True)
        report["passed"] = (len(report["fixtures"]) == 8 and
                            all(f["status"] == "PASS" for f in report["fixtures"].values()))
    except Exception as exc:
        report["error"] = "%s: %s" % (type(exc).__name__, exc)
        print(report["error"], file=sys.stderr)
    finally:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with args.out_json.open("w", encoding="utf-8") as out:
            json.dump(report, out, sort_keys=True, allow_nan=False, indent=2)
            out.write("\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
