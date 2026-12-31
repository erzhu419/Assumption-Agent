r"""Run F01-F08 on a dedicated, idle CARLA 0.9.15 server (Python 3.8).

Example from Hegel Machine, with binaries and output outside the checkout:
    python3.8 scripts/hegel_contingency/run_carla_8fixtures.py \
        --worker-python /path/to/python3.11 --out-json /tmp/fixtures.json

The evaluator owns the only tick clock. Only observable_step's output goes
to the policy. Frames and actor IDs in the report are evaluator-local.
F02 reloads the dedicated world before every replay.
"""
import argparse
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
from threading import Condition
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from hegel_contingency.canonical import canonical_digest
from hegel_contingency.tree_telemetry import append_front_observation_v44
from hegel_contingency.contact_adjudication import CONTROL_FIELDS, is_impulse_vector_v44
from hegel_contingency.ipc_protocol import (
    SCHEMA_VERSION, WorkerProcessClient, encode_msg, make_step, validate_feedback,
)


DT = .05
SPINUP_TICKS = 3
SEED = 419
SEDAN = "vehicle.tesla.model3"
VAN = "vehicle.mercedes.sprinter"
PERSON = "walker.pedestrian.0001"


def check(condition, message):
    if not condition:
        raise AssertionError(message)


class ActorFloorDrop(AssertionError):
    """An actor failed to settle on the streamed road surface."""


class EgoSettleTimeout(ActorFloorDrop):
    """A collision-free ego failed to come to rest before observation."""


class SampledRouteExit(AssertionError):
    """The ego left the route without a confirmed impact at observation time."""


class PostCollisionRouteExit(RuntimeError):
    """A recorded ego impact left no remaining forward route samples."""


def rpc_timeout_s(default):
    value = float(os.environ.get("HC_CARLA_RPC_TIMEOUT_S", default))
    if not math.isfinite(value) or value <= 0.:
        raise ValueError("HC_CARLA_RPC_TIMEOUT_S must be finite and positive")
    return value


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
        self.on_contact = self.on_late_contact = None
        self._frozen = self.late_after_freeze = False
        self._last_event_mono = 0.

    def freeze(self, *, on_late=None):
        """Seal the list and hand off any late dispatch racing hook installation."""
        with self.condition:
            self._frozen = True
            if on_late is not None:
                self.on_late_contact = on_late
            late = self.late_after_freeze
        if late and on_late is not None:
            on_late()

    def __call__(self, event):
        with self.condition:
            if self._frozen:
                self.late_after_freeze = True
                callback, args = self.on_late_contact, ()
            else:
                self._last_event_mono = time.monotonic()
                hit = dict(run_id=self.run_id, frame=int(event.frame), timestamp=float(event.timestamp),
                           actor_id=getattr(event.actor, "id", None),
                           other_actor_id=getattr(event.other_actor, "id", None),
                           normal_impulse=xyz(event.normal_impulse))
                self.events.append(hit)
                callback, args = self.on_contact, (hit,)
            self.condition.notify_all()
        # Do not hold a sensor lock while persisting a joint checkpoint.
        if callback is not None:
            callback(*args)

    def clear_pre_observation(self, observation_start_frame):
        """Remove only pre-observation road landings, preserving raw evidence on overlap."""
        with self.condition:
            early = [row for row in self.events if row["frame"] < observation_start_frame]
            for row in early:
                other = row.get("other_actor_id")
                if type(other) is not int or other != 0:
                    raise RuntimeError("%s: pre-observation collision at frame %d with actor %r"
                                       % (self.run_id, row["frame"], other))
            if early:
                self.events[:] = [row for row in self.events if row["frame"] >= observation_start_frame]
            return len(early)

    def drain(self):
        # Wait for a quiet interval, including callbacks already dispatched at stop.
        with self.condition:
            deadline = time.monotonic() + 3.
            while self.condition.wait(timeout=.25):
                check(time.monotonic() < deadline, "collision stream did not quiesce")

    def snapshot(self):
        with self.condition:
            return list(self.events)


def drain_collision_logs(logs, *, quiet_s=.25, timeout_s=3.):
    """Wait one shared quiet interval across all live sensor logs instead of sleeping per log."""
    logs = [log for log in logs if log is not None]
    if not logs:
        return
    if len(logs) == 1 or any(
            type(log) is not CollisionLog or "drain" in getattr(log, "__dict__", {})
            for log in logs):
        for log in logs:
            log.drain()
        return
    deadline = time.monotonic() + timeout_s
    start = time.monotonic()
    while True:
        last = start
        for log in logs:
            with log.condition:
                if log._last_event_mono > last:
                    last = log._last_event_mono
        now = time.monotonic()
        remaining = quiet_s - (now - last)
        if remaining <= 0.:
            return
        check(now < deadline, "collision stream did not quiesce")
        time.sleep(min(remaining, .05))


def _live_ego_contact_checkpoint(e, start_frame):
    """Wait for dispatched callbacks without stopping or consuming the sensor."""
    e.log.drain()
    frames = [hit["frame"] - start_frame for hit in e.log.snapshot() if start_frame <= hit["frame"] <= e.frame]
    return min(frames, default=None), e.frame, len(frames)


def clear_settle_contacts(episode):
    """Count ground landings once across the initial check and final sensor drain."""
    timeline = episode.run.setdefault("timeline", {})
    cutoff = timeline.get("observation_start_frame")
    if cutoff is None:
        # A failed settle or first floor check never reached observation.
        # If the first tick itself failed, all buffered callbacks are early.
        cutoff = episode.frame + 1 if episode.frame is not None else math.inf
    overlaps = []
    for log in (getattr(episode, "log", None), *getattr(episode, "scene_logs", {}).values()):
        if log is not None:
            try:
                count = log.clear_pre_observation(cutoff)
            except RuntimeError as exc:
                overlaps.append(str(exc))
                continue
            if count:
                key = "settle_ground_contacts_cleared"
                timeline[key] = timeline.get(key, 0) + count
    if overlaps:
        raise RuntimeError(", ".join(overlaps))


def stationary_chain(run):
    ids = run["actors"]

    def first_contact(name):
        frames = [e["frame"] for e in run["collisions"]
                  if e["actor_id"] == ids["ego"] and e["other_actor_id"] == ids[name]]
        check(frames, "missing raw ego/" + name + " collision")
        return min(frames)

    rear, front = first_contact("rear"), first_contact("lead")
    check(ids["lead"] != ids["rear"] and front >= rear, "wrong chain order or pair")

    def ego_speed(frame):
        rows = [a for s in run["snapshots"] if s["frame"] == frame
                for a in s["actors"] if a["actor_id"] == ids["ego"]]
        check(len(rows) == 1, "missing unique ego snapshot around rear contact")
        return math.hypot(*(rows[0][k] for k in ("vx", "vy", "vz")))

    before, contact = ego_speed(rear - 1), ego_speed(rear)
    check(before < .1, "ego was moving before rear impact")
    # Neither snapshot observes the official evaluator's callback-time velocity.
    return dict(rear_frame=rear, front_frame=front, pre_impact_speed_mps=before,
                contact_frame_speed_mps=contact, speed_source="preceding_snapshot",
                stopped_before_impact=before < .1, official_filter_outcome="unobserved")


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


def compatible_label(actor, label_str) -> bool:
    """cast_ray supplies semantic labels and positions but no actor IDs."""
    if actor.type_id.startswith("walker."):
        return label_str == "Pedestrians"
    return (actor.type_id.startswith("vehicle.")
            and label_str in ("Car", "Truck", "Bus", "Vehicles"))


def inside(actor, point, *, tight=False):
    # Only a semantically identified vehicle can claim its mirror overhang.
    vehicle = actor.type_id.startswith("vehicle.") and not tight
    mx, my, mz = (.25, .35, .25) if vehicle else (.15, .15, .20)
    tf, box = actor.get_transform(), actor.bounding_box
    x, y = project(tf, point)
    return (abs(x - box.location.x) <= box.extent.x + mx
            and abs(y - box.location.y) <= box.extent.y + my
            and abs(point.z - tf.location.z - box.location.z) <= box.extent.z + mz)


def attribute_none_hit(ego, target_actor, other_actors, point, transparent_triggers=()):
    """Positively attribute a NONE ray hit before allowing it to be skipped.

    Unattributed NONE returns remain opaque blockers. Third-party spawned actors
    always take precedence and are never skipped.
    """
    if any(inside(a, point, tight=False) for a in other_actors):
        return None
    if inside(ego, point, tight=True):
        return "ego_self_collider"
    if inside(target_actor, point, tight=False):
        return "target_self_collider"
    # CARLA 0.9.15 walkers emit concentric UE4 NONE collision/AI shell hits up to
    # ~0.85 m horizontally around their own center (verified in isolation on empty road).
    if target_actor.type_id.startswith("walker."):
        tf, box = target_actor.get_transform(), target_actor.bounding_box
        x, y = project(tf, point)
        if (math.hypot(x - box.location.x, y - box.location.y) <= .90
                and abs(point.z - tf.location.z - box.location.z) <= box.extent.z + .25):
            return "target_walker_self_shell"
    for trig in transparent_triggers:
        tx, ty, tz = trig["point"]
        if math.hypot(point.x - tx, point.y - ty) <= .75 and abs(point.z - tz) <= 1.25:
            return "verified_transparent_map_trigger"
    return None


def cast_ray_global(api, world, start, end, origin_offset=(0., 0.)):
    """Work around CARLA 0.9.15 LargeMap CastRay omitting GlobalToLocal on inputs.

    CARLA 0.9.15 converts cast_ray outputs via LocalToGlobalLocation but passes
    inputs directly to UE4 LineTraceMultiByChannel in local tile coordinates.
    Subtracting the verified tile origin (0, 0 on non-LargeMap towns) restores
    exact global raycasts with returned hit locations already in global coords.
    """
    ox, oy = origin_offset
    if ox == 0. and oy == 0.:
        return world.cast_ray(start, end)
    return world.cast_ray(
        api.Location(x=start.x - ox, y=start.y - oy, z=start.z),
        api.Location(x=end.x - ox, y=end.y - oy, z=end.z),
    )


def detect_largemap_ray_origin_at_point(api, world, loc):
    """Detect active CARLA LargeMap tile origin offset using ground_projection parity."""
    if (not hasattr(world, "ground_projection") or not hasattr(world, "cast_ray")
            or not all(isinstance(getattr(loc, k, None), (int, float)) for k in ("x", "y", "z"))):
        return (0., 0.)
    gp = world.ground_projection(api.Location(x=loc.x, y=loc.y, z=loc.z + 2.), 10.)
    if gp is None:
        return (0., 0.)
    target = getattr(gp, "location", None)
    if not all(isinstance(getattr(target, k, None), (int, float)) for k in ("x", "y", "z")):
        return (0., 0.)

    def _hits_target(ox, oy):
        a = api.Location(x=target.x - ox, y=target.y - oy, z=target.z + 2.)
        b = api.Location(x=target.x - ox, y=target.y - oy, z=target.z - 2.)
        for h in world.cast_ray(a, b):
            if (abs(h.location.x - target.x) < .25 and abs(h.location.y - target.y) < .25
                    and abs(h.location.z - target.z) < 2.):
                return True
        return False

    if _hits_target(0., 0.):
        return (0., 0.)
    bx = round(target.x / 1000.) * 1000.
    by = round(target.y / 1000.) * 1000.
    for dx in (0., -1000., 1000., -2000., 2000.):
        for dy in (0., -1000., 1000., -2000., 2000.):
            if _hits_target(bx + dx, by + dy):
                return (float(bx + dx), float(by + dy))
    return (0., 0.)


def detect_largemap_ray_origin(api, world, actor):
    """Detect active CARLA LargeMap tile origin offset verified directly on actor."""
    if not hasattr(world, "cast_ray") or not hasattr(actor, "get_location") or not hasattr(api, "Location"):
        return (0., 0.)
    loc = actor.get_location()
    if not all(isinstance(getattr(loc, k, None), (int, float)) for k in ("x", "y", "z")):
        return (0., 0.)

    def _hits_actor(ox, oy):
        a = api.Location(x=loc.x - ox, y=loc.y - oy, z=loc.z + 3.)
        b = api.Location(x=loc.x - ox, y=loc.y - oy, z=loc.z - 2.)
        for h in world.cast_ray(a, b):
            if (abs(h.location.x - loc.x) < .35 and abs(h.location.y - loc.y) < .35
                    and abs(h.location.z - loc.z) < 2.5 and compatible_label(actor, str(h.label))):
                return True
        return False

    if _hits_actor(0., 0.):
        return (0., 0.)
    bx = round(loc.x / 1000.) * 1000.
    by = round(loc.y / 1000.) * 1000.
    for dx in (0., -1000., 1000., -2000., 2000.):
        for dy in (0., -1000., 1000., -2000., 2000.):
            if _hits_actor(bx + dx, by + dy):
                return (float(bx + dx), float(by + dy))
    return detect_largemap_ray_origin_at_point(api, world, loc)


def verify_corridor_transparent_triggers(api, world, path, sign, ray_origin=(0., 0.)):
    """Optically verify empty-road NONE map trigger volumes via CARLA depth camera.

    Only NONE hits present on the completely empty road whose rendered depth pixel
    lies strictly > 1.0 m behind the raycast hit are certified transparent.
    """
    import queue

    raw_candidates = []
    # Scan forward and backward along ego lane and adjacent lane at driving height.
    for dy in (0., sign * 1.0, sign * 2.0, sign * 3.0, sign * 3.8):
        p_start = transformed(api, path[0].transform, 0., dy, 1.15)
        p_end = transformed(api, path[22].transform, 0., dy, 1.15)
        for h in cast_ray_global(api, world, p_start, p_end, ray_origin):
            if str(h.label) == "NONE":
                raw_candidates.append((p_start, h.location))
        for h in cast_ray_global(api, world, p_end, p_start, ray_origin):
            if str(h.label) == "NONE":
                raw_candidates.append((p_end, h.location))
    # Deduplicate candidate points on a 0.5 m grid.
    dedup = {}
    for orig, loc in raw_candidates:
        key = (round(loc.x * 2.), round(loc.y * 2.))
        if key not in dedup and orig.distance(loc) >= 2.0:
            dedup[key] = (orig, loc)
    if not dedup:
        return []
    prev = world.get_settings()
    st = world.get_settings()
    st.synchronous_mode = True
    if isinstance(getattr(st, "no_rendering_mode", None), bool):
        st.no_rendering_mode = False
    st.fixed_delta_seconds = DT
    verified = []
    bp = world.get_blueprint_library().find("sensor.camera.depth")
    bp.set_attribute("image_size_x", "64")
    bp.set_attribute("image_size_y", "64")
    bp.set_attribute("fov", "30")
    try:
        world.apply_settings(st)
        for orig, loc in dedup.values():
            dx, dy, dz = loc.x - orig.x, loc.y - orig.y, loc.z - orig.z
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if dist < 2.0:
                continue
            # Position camera 4 m in front of the NONE plane along the ray.
            back = min(dist - .5, 4.0)
            ux, uy, uz = dx / dist, dy / dist, dz / dist
            cam_loc = api.Location(x=loc.x - ux * back, y=loc.y - uy * back, z=loc.z - uz * back)
            yaw = math.degrees(math.atan2(uy, ux))
            pitch = math.degrees(math.atan2(uz, math.hypot(ux, uy)))
            q = queue.Queue()
            cam = world.spawn_actor(bp, api.Transform(cam_loc, api.Rotation(pitch=pitch, yaw=yaw)))
            try:
                cam.listen(q.put)
                world.tick()
                img = q.get(timeout=5.0)
                # Center pixel (row=32, col=32) in BGRA byte stream -> CARLA depth in meters.
                off = (32 * 64 + 32) * 4
                b, g, r = img.raw_data[off], img.raw_data[off + 1], img.raw_data[off + 2]
                depth_m = (r + g * 256. + b * 65536.) / 16777215. * 1000.
                if depth_m > back + 1.0:
                    verified.append(dict(point=list(xyz(loc)), camera_dist_m=back,
                                         rendered_depth_m=depth_m))
            finally:
                cam.stop()
                cam.destroy()
    finally:
        world.apply_settings(prev)
    return verified


_R8_OPT_INS = ("enable_v52_certified_recovery", "enable_v52_obligation_monitor")
_V52_OPT_INS = ("enable_v52_shared_profile", "enable_v52_arrival_window", "enable_v52_early_handback",
                *_R8_OPT_INS)
_TREE_AUTHORITY_FIELDS = ("settings_digest", "authority_mode", "compiled_bytecode_digest", "leaf_support_digest")
_WORKER_COMMAND_FIELDS_V44 = ("decision_state_digest", "u_base", "u_proposed", "u_selected",
                              "arbitration_reason", "guard_state")
_OPTIONAL_WORKER_FIELDS_V44 = ("command_guard_state", "emergency_active")


def _drive_timeout_v44(name, message):
    """The only tick exceptions eligible for server frame confirmation."""
    return (name in ("RuntimeError", "TimeoutError")
            and any(term in message.lower() for term in ("time-out", "timeout", "timed out")))


def _tree_decision_digest(receipt):
    """Bind the worker's opaque state and the public routing evidence in the offer."""
    fields = ("executor_state_digest", "tree_sha256", "node_path", "mask", "owner_leaf",
              "selected_contract_id", "route_status", "snapshot", "occluder_sign", "history_ready", "bound",
              "emergency_active", "j_base", "phase", "support_digest", "discover_prior_probe",
              "continuation_policy", "leaf_support_state", "raw_mask", "raw_route_status",
              "authority_path", "leaf_uid", "guard_state", "trigger_activate", "trigger_reason",
              "trigger_status") + _TREE_AUTHORITY_FIELDS
    if any(key not in receipt for key in fields):
        raise ValueError("missing tree decision evidence")
    fields += tuple(k for k in ("command_guard_state", "monitor_record", "continuation_mode",
                                "physically_feasible", "revision_count", "revision_applied",
                                "protective_handoff_mode", *_V52_OPT_INS) if k in receipt)
    # Keep legacy offers byte-identical while binding alternative wait rules.
    if receipt.get("wait_mode", "full_wait") != "full_wait":
        fields += ("wait_mode",)
    return canonical_digest({key: receipt[key] for key in fields})


def _unsupported_request(receipt):
    """Recognize a denied leaf request only with a consistent, fail-closed receipt."""
    if receipt.get("route_status") != "UNSUPPORTED_LEAF_PASS":
        return False
    # A physical latch can still own the veto when support drops at BASE.
    latched = (receipt.get("trigger_reason") == "locus_latched" and receipt.get("phase") == "BASE"
               and receipt.get("selected_contract_id") is None)
    if (receipt.get("raw_route_status") != "REQUEST" or type(receipt.get("raw_mask")) is not int
            or receipt["raw_mask"] <= 0 or type(receipt.get("mask")) is not int or receipt["mask"] != 0
            or receipt.get("guard_state") != "INSUFFICIENT_SUPPORT" or receipt.get("command_guard_state") != "OUT"
            or receipt.get("trigger_activate") is not False or receipt.get("trigger_status") != "PASS"
            or not (latched or receipt.get("trigger_reason") == "unsupported_leaf")):
        raise ValueError("inconsistent unsupported leaf guard state")
    return True


def _command_guard(receipt):
    guard = receipt.get("command_guard_state", receipt["guard_state"])
    unsupported = receipt["arm"] == "HEGEL_TREE" and _unsupported_request(receipt)
    if not unsupported and guard != receipt["guard_state"]:
        raise ValueError("command guard disagrees with policy guard")
    return guard


def _worker_digest_v44(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _worker_arm_v44(run):
    arm = run.get("config", {}).get("arm", run.get("arm"))
    if (not arm or run.get("arm", arm) != arm or "prior_sha256" not in run
            or run["prior_sha256"] is not None and not _worker_digest_v44(run["prior_sha256"])
            or not _worker_digest_v44(run.get("settings_digest"))):
        raise ValueError("missing or inconsistent worker reset identity")
    return arm


def _verify_worker_identity_v44(run, reply):
    arm = _worker_arm_v44(run)
    if not isinstance(reply, Mapping) or reply.get("ok") is not True:
        raise ValueError("missing or unsuccessful worker reply")
    if (reply.get("arm") != arm
            or "prior_sha256" not in reply or reply["prior_sha256"] != run["prior_sha256"]
            or (arm != "B0" or "settings_digest" in reply) and reply.get("settings_digest") != run["settings_digest"]):
        raise ValueError("worker arm, prior or settings_digest disagrees with reset")
    if arm == "HEGEL_TREE":
        if reply.get("decision_state_digest") != _tree_decision_digest(reply):
            raise ValueError("worker tree routing fields disagree with decision_state_digest")
        # The reset and wire replies call the support file's SHA-256 support_digest.
        # leaf_support_digest separately commits the parsed support document.
        if (any(k not in run or reply[k] != run[k] for k in ("tree_sha256", "support_digest",
                                                            *_TREE_AUTHORITY_FIELDS))
                or any(source.get("leaf_support_sha256", run["support_digest"]) != run["support_digest"]
                       for source in (run, run.get("config", {}), reply))):
            raise ValueError("worker tree authority disagrees with reset")


def _pid_errors_v44(step, a_lat_max):
    """Mirror TrackSPlanner's observable PID inputs without importing its 3.10 dataclasses."""
    ego = step["ego"]
    v = ego["speed_mps"]
    target = min(ego["speed_limit_mps"], math.sqrt(a_lat_max / max(abs(ego["curvature_inv_m"]), 1e-4)))
    stop = ego["red_light_stop_dist_m"]
    if stop is not None:
        target = min(target, math.sqrt(2 * 3. * max(0., stop - 2.)))
    for track in step["visible_front_tracks"]:
        if abs(track.get("lateral_m", 0.)) <= 2.:
            lead = track["speed_mps"]
            desired = 2. + max(0., 1.25 * v + v * (v - lead) / (2 * math.sqrt(1.5 * 3.)))
            target = min(target, max(0., lead + (track["gap_m"] - desired) / 1.25))
    lookahead = max(4., .8 * v)
    x, y = lookahead, -ego["lateral_offset_m"]
    for px, py in step["route_waypoints_local"]:
        if px > 0:
            x, y = px, py
            if x >= lookahead:
                break
    y += 0.  # Track S uses the unshifted pursuit target, including its signed zero.
    steer = min(1., max(-1., math.atan2(2 * 2.8 * y, x * x + y * y) / .65))
    return target - v, steer, target == ego["speed_limit_mps"]


def _local_replay_server_v44(arm):
    """Only the worker interpreter can import Track S and the tree router."""
    if arm == "HEGEL_TREE":
        from run_carla_dev12_matrix import _tree_worker
        return _tree_worker()
    from hegel_contingency.contingency_arms import UnifiedPolicyWorkerServer
    return UnifiedPolicyWorkerServer()


def _next_worker_prefix_v44(prefix, final):
    # The verified feedback trace commits both observation_digest and the
    # offered trace, including the decision state. Keep the original link format.
    return canonical_digest([prefix, final["trace_digest"]])


def _check_worker_prefix_v44(record, prefix):
    if "worker_prefix_digest" not in record or record["worker_prefix_digest"] != prefix:
        raise ValueError("worker controller memory prefix missing or changed within trace")


def _matches_worker_replay_v44(reply, expected, extra):
    fields = ("front_history_digest",) + _WORKER_COMMAND_FIELDS_V44 + extra
    fields += tuple(k for k in _OPTIONAL_WORKER_FIELDS_V44 if k in reply or k in expected)
    return (all(k in reply and k in expected for k in fields)
            and encode_msg({k: reply[k] for k in fields}) == encode_msg({k: expected[k] for k in fields}))


class _WorkerHistoryV44:
    """Advance an independent executor on observations and measured feedback only."""

    def __init__(self, arm, settings_digest, config=None, *, replay=None, historical=False, require_prefix=True):
        self.arm, self.settings = arm, settings_digest
        self.replay = replay
        self.prefix = None
        self.linked = require_prefix
        self.historical = historical
        self.front = []
        self.extended = arm != "B0"
        if arm == "B0_emg":
            # The legacy non-predictive worker, unlike the frozen /4 arm, has no front history.
            self.extended = None if config is None else config.get("monitor_version") == "predictive_v1"
        self.require_fresh = arm in ("B0_emg", "HEGEL_TREE") or (config or {}).get("require_full_history", False)
        self.a_lat_max = (config or {}).get("a_lat_max", 2.5)
        self.ego_brake = None if historical or config is None else config.get("ego_brake_mps2", 8.)
        self.pid = dict(speed_integral=0., prev_speed_error=0., steer_integral=0., prev_steer_error=0.,
                        tick_count=0, last_applied=dict(throttle=0., steer=0., brake=0., gear=0,
                                                       hand_brake=False, reverse=False, manual_gear_shift=False))
        self.b0_memory = canonical_digest(self.pid) if arm == "B0" else None

    def _memory(self, pid, front):
        if self.extended:
            return canonical_digest(dict(planner=pid, front_history_digest=front))
        return pid

    def check_prefix(self, tick):
        # B0 can have identical PID and commands after different observations.
        # New acquisitions retain the entire preceding feedback chain as well.
        if self.linked or "worker_prefix_digest" in tick:
            _check_worker_prefix_v44(tick, self.prefix)
            self.linked = True

    def observe(self, step, reply, *, live_offer=False):
        # The offer wraps the *previous* PID in the *current* front history.
        if (not _worker_digest_v44(reply.get("decision_state_digest"))
                or self.arm == "HEGEL_TREE" and not _worker_digest_v44(reply.get("executor_state_digest"))):
            raise ValueError("invalid worker decision state digest")
        if self.extended is None:
            self.extended = reply["front_history_digest"] != canonical_digest([])
        if self.extended:
            append_front_observation_v44(self.front, step, require_fresh=self.require_fresh)
        front = canonical_digest(self.front)
        if reply["front_history_digest"] != front:
            raise ValueError("worker front history differs from committed observations")
        if self.arm == "B0":
            if live_offer or (self.linked and not self.historical) or "worker_prefix_digest" in reply:
                _check_worker_prefix_v44(reply, self.prefix)
            if self.settings is not None and reply["decision_state_digest"] != canonical_digest(
                    dict(schema=SCHEMA_VERSION, settings=self.settings, memory_before=self.b0_memory)):
                raise ValueError("worker B0 decision does not continue previous controller memory")
        elif live_offer and "worker_prefix_digest" in reply:
            _check_worker_prefix_v44(reply, self.prefix)
        if self.replay is not None:
            # previous_front includes the prior *ego* state, absent from the
            # PID and rolling front channel. Only the executor can reproduce
            # its decision digest, including monitor, ownership and queue state.
            expected = self.replay(step)
            fields = ("executor_state_digest",) if self.arm == "HEGEL_TREE" else ()
            if live_offer:
                fields += ("controller_memory_digest", "trace_digest")
            if not _matches_worker_replay_v44(reply, expected, fields):
                raise ValueError("worker offer disagrees with replayed controller memory or executor state")
            return
        pid = canonical_digest(self.pid)
        if live_offer and reply.get("controller_memory_digest") != self._memory(pid, front):
            raise ValueError("worker offer does not continue previous controller memory")

    def feedback(self, step, final):
        if not _worker_digest_v44(final.get("controller_memory_digest")):
            raise ValueError("invalid worker controller memory digest")
        self.prefix = _next_worker_prefix_v44(self.prefix, final)
        if self.arm == "B0":
            self.b0_memory = final["controller_memory_digest"]
        if self.replay is not None:
            expected = self.replay(dict(cmd="feedback", applied=final["u_applied"]))
            if not _matches_worker_replay_v44(final, expected, ("controller_memory_digest", "trace_digest", "u_applied")):
                raise ValueError("worker feedback disagrees with replayed controller memory")
            return expected
        base, applied = final["u_base"], final["u_applied"]
        speed, steer, at_limit = _pid_errors_v44(step, self.a_lat_max)
        speed_i, steer_i = self.pid["speed_integral"], self.pid["steer_integral"]
        tick = self.pid["tick_count"]
        # Post-feedback memory overwrites both previous errors. Check the
        # proposal that consumed them before advancing either integrator.
        dv = (speed - self.pid["prev_speed_error"]) / DT if tick else 0.
        accel = .95 * speed + .10 * speed_i + .02 * dv
        if at_limit:
            accel = max(-1.6, accel)
        # Unregistered legacy traces can lack the braking calibration.
        if (base["throttle"] != min(1., max(0., accel / 3.))
                or self.ego_brake is not None and base["brake"] != min(1., max(0., -accel / self.ego_brake))
                or base["gear"] or base["hand_brake"] or base["reverse"] or base["manual_gear_shift"]):
            raise ValueError("worker base proposal disagrees with controller memory at %d" % tick)
        # TrackSPlanner.apply_feedback freezes overridden or saturated channels independently.
        if (abs(base["throttle"] - applied["throttle"]) < 1e-6
                and abs(base["brake"] - applied["brake"]) < 1e-6
                and max(applied["throttle"], applied["brake"]) < 1. and not applied["hand_brake"]):
            speed_i = min(5., max(-5., speed_i + DT * speed))
        integrate = abs(base["steer"] - applied["steer"]) < 1e-6 and abs(applied["steer"]) < 1.
        # Match causal_recovery_audit's libm allowance. atan2 divided by .65 can
        # differ by two ULPs. Python 3.8 lacks nextafter. Require the exact
        # recorded base steering and full feedback hash for any adjacent value.
        for offset in (0, -1, 1, -2, 2):
            error = steer
            if offset:
                if not steer or abs(steer) == 1.:
                    break
                bits = struct.unpack(">Q", struct.pack(">d", abs(steer)))[0] + offset
                if bits < 0:
                    continue
                error = math.copysign(struct.unpack(">d", struct.pack(">Q", bits))[0], steer)
            derivative = (error - self.pid["prev_steer_error"]) / DT if tick else 0.
            if min(1., max(-1., error + .04 * steer_i + .005 * derivative)) != base["steer"]:
                continue
            pid = dict(speed_integral=speed_i, prev_speed_error=speed, prev_steer_error=error,
                       steer_integral=min(1., max(-1., steer_i + DT * error)) if integrate else steer_i,
                       tick_count=tick + 1, last_applied=applied)
            if final["controller_memory_digest"] == self._memory(canonical_digest(pid), final["front_history_digest"]):
                self.pid = pid
                return
        raise ValueError("worker feedback controller memory: causal state divergence at %d" % tick)


def _verify_drive_trace_v44(run, step, offer, final=None):
    """Authenticate the provisional command before actuation, then bind actual feedback."""
    _verify_worker_identity_v44(run, offer)
    keys = ("observation_digest", "front_history_digest", "prior_sha256")
    if offer["arm"] != "B0":
        keys += ("settings_digest",)
    shared = keys + ("arm",) + _WORKER_COMMAND_FIELDS_V44
    shared += tuple(k for k in _OPTIONAL_WORKER_FIELDS_V44 if k in offer or final is not None and k in final)
    check(all(k in offer for k in shared) and offer.get("controller_memory_digest"), "missing worker command binding")
    check("emergency_active" not in offer or type(offer["emergency_active"]) is bool,
          "invalid worker emergency flag")
    check(offer["observation_digest"] == canonical_digest(step), "worker observation digest mismatch")
    for field in ("u_base", "u_proposed", "u_selected", "u_applied"):
        validate_feedback(dict(cmd="feedback", applied=offer.get(field)))
    check(encode_msg(offer["u_applied"]) == encode_msg(offer["u_selected"]), "worker provisional control mismatch")
    bindings = {k: offer[k] for k in keys}
    path = dict(schema="command/1", u_base=offer["u_base"], u_proposed=offer["u_proposed"],
                u_selected=offer["u_selected"], arbitration_reason=offer["arbitration_reason"],
                guard_state=_command_guard(offer))
    check(isinstance(path["arbitration_reason"], str) and path["arbitration_reason"].strip()
          and path["guard_state"] in ("ACTIVE", "GRAY", "OUT", "BYPASSED"), "invalid worker command reason")
    decision = canonical_digest(dict(path, u_applied=offer["u_selected"], causal_state=dict(
        bindings, decision_state_digest=offer["decision_state_digest"])))
    check(offer.get("trace_digest") == decision, "worker offer trace mismatch")
    if final is None:
        return
    _verify_worker_identity_v44(run, final)
    check("controller_memory_digest" in final and all(k in final for k in shared)
          and encode_msg({k: offer[k] for k in shared}) == encode_msg({k: final[k] for k in shared}),
          "worker offer and feedback decision mismatch")
    validate_feedback(dict(cmd="feedback", applied=final.get("u_applied")))
    feedback = canonical_digest(dict(path, u_applied=final["u_applied"], causal_state=dict(
        bindings, decision=decision, memory_after=final["controller_memory_digest"])))
    check(final.get("trace_digest") == feedback, "worker feedback trace mismatch")


def _verify_retained_decision_v44(run, history, tick):
    """A retained offer is represented by its digest and the shared fields in the final receipt."""
    step, final = tick["observation"], tick["receipt"]
    offer = dict(final, u_applied=final["u_selected"], trace_digest=tick["offered_trace"])
    _verify_drive_trace_v44(run, step, offer, final)
    history.check_prefix(tick)
    history.observe(step, final)
    history.feedback(step, final)


def _start_worker_history_v44(run, worker_python, stack):
    """Use the same independent executor for live driving and shared-prefix reuse."""
    arm, config = _worker_arm_v44(run), run["config"]
    if worker_python is None:
        replay = _local_replay_server_v44(arm).handle
    else:
        # Keep worker-only imports out of the Python 3.8 CARLA evaluator.
        here = Path(__file__).resolve()
        script = (here.with_name("run_carla_dev12_matrix.py") if arm == "HEGEL_TREE"
                  else here.parents[2] / "src/hegel_contingency/contingency_arms.py")
        worker = WorkerProcessClient(worker_python, script)
        stack.callback(worker.close)
        replay = worker.request
    reset = replay(dict(cmd="reset", mode="contingency", episode_id="verification", config=config))
    fields = ("settings_digest", "prior_sha256")
    if arm == "HEGEL_TREE":
        fields += ("tree_sha256", "tree_file_sha256", "support_digest", *_TREE_AUTHORITY_FIELDS)
    if reset["arm"] != arm or any(reset[k] != run[k] for k in fields):
        raise ValueError("worker replay reset disagrees with live reset")
    history = _WorkerHistoryV44(arm, reset["settings_digest"], config, replay=replay)
    for tick in run["decisions"]:
        _verify_retained_decision_v44(run, history, tick)
    return history


def _verify_drive_feedback_v44(run, history, step, offer, final):
    _verify_drive_trace_v44(run, step, offer, final)
    prefix = history.prefix
    if offer["arm"] == "B0" or "worker_prefix_digest" in final:
        _check_worker_prefix_v44(final, prefix)
    history.feedback(step, final)
    return prefix


def _record_drive_feedback(episode, prev_frame, step, offer, latency):
    actual = command(episode.ego)
    episode.worker_request_pending = True
    final = episode.worker.request(dict(cmd="feedback", applied=actual))
    check(isinstance(final, Mapping), "missing worker feedback")
    link = {}
    if getattr(episode, "instrument_all_scene_actors", False):
        link["worker_prefix_digest"] = _verify_drive_feedback_v44(
            episode.run, episode._worker_history_v44, step, offer, final)
    check(encode_msg(final["u_applied"]) == encode_msg(actual), "worker feedback mismatch")
    episode.worker_request_pending = False
    episode.run["decisions"].append(dict(frame=prev_frame, applied_frame=episode.frame, observation=step,
                                         policy_ns=latency, offered_trace=offer.get("trace_digest"),
                                         receipt=final, **link))
    return final


class Episode:
    min_speed_limit_mps = 0.0
    instrument_all_scene_actors = False

    def __init__(self, harness, run, include_lane_geometry: bool = False, *, instrument_all_scene_actors=False):
        self.api, self.world, self.run = harness.api, harness.world, run
        self.include_lane_geometry = include_lane_geometry
        self.instrument_all_scene_actors = instrument_all_scene_actors
        self.client = getattr(harness, "client", None)
        self.path, self.sign = harness.path, harness.sign
        self.ego_spawn_transform = getattr(harness, "ego_spawn_transform", None)
        self.transparent_triggers = getattr(harness, "transparent_triggers", ())
        raw_origin = getattr(harness, "ray_origin", (0., 0.))
        self.ray_origin = (tuple(raw_origin) if isinstance(raw_origin, (tuple, list))
                           and len(raw_origin) == 2 else (0., 0.))
        self.worker_python = harness.args.worker_python
        self.actors = {}
        self.spawn_road_z = {}
        self.frame = None
        self.sensor = self.worker = self.tm = None
        self.log = CollisionLog(run["name"])
        self.scene_sensors = {}
        self.scene_logs = {}
        self.blueprints = self.world.get_blueprint_library()

    @contextmanager
    def rpc_guard(self):
        """Keep an enclosing drive pending through feedback, even across nested setup calls."""
        if not self.instrument_all_scene_actors:
            yield
            return
        pending = getattr(self, "applied_rpc_pending", False)
        self.applied_rpc_pending = True
        try:
            yield
        except BaseException:
            # A failed ego spawn may precede the runner receiving the Episode.
            self.run["unobserved_final_rpc_effect"] = True
            raise
        else:
            self.applied_rpc_pending = pending

    def apply_controls(self, pairs):
        """Synchronously queue vehicle controls before the next server tick."""
        cmds = [self.api.command.ApplyVehicleControl(actor.id, ctrl) for actor, ctrl in pairs]
        if cmds:
            with self.rpc_guard():
                responses = self.client.apply_batch_sync(cmds, False)
                check(all(not r.error for r in responses), "apply_batch_sync failed")

    def spawn(self, role, model, x, y=0.):
        if role == "ego" and self.ego_spawn_transform is not None:
            transform = self.ego_spawn_transform
            z = getattr(transform.location, "z", None)
            if isinstance(z, (int, float)):
                self.spawn_road_z[role] = z - .25
        else:
            # Original fixture placement on the nominal 5 m lane samples.
            pos = 9. + x / 5.
            idx = int(pos)
            a, b = self.path[idx].transform, self.path[idx + 1].transform
            loc = transformed(self.api, a, (pos - idx) * 5., y, 0.)
            self.spawn_road_z[role] = a.location.z + (pos - idx) * (b.location.z - a.location.z)
            loc.z = self.spawn_road_z[role] + (.95 if model == PERSON else .25)
            transform = self.api.Transform(loc, a.rotation)
        bp = self.blueprints.find(model)
        if bp.has_attribute("is_invincible"):
            bp.set_attribute("is_invincible", "false")
        if role == "ego" and bp.has_attribute("role_name"):
            bp.set_attribute("role_name", "hero")
        with self.rpc_guard():
            actor = self.world.try_spawn_actor(bp, transform)
        check(actor is not None, "blocked spawn for " + role)
        self.actors[role] = actor
        self.run["actors"][role] = actor.id
        self.run["models"][role] = model
        if role == "ego":
            self.ego = actor
            with self.rpc_guard():
                self.sensor = self.world.spawn_actor(self.blueprints.find("sensor.other.collision"),
                                                     self.api.Transform(), attach_to=actor)
                self.sensor.listen(self.log)
        elif self.instrument_all_scene_actors or role == "rear" and callable(getattr(self.world, "spawn_actor", None)):
            try:
                sensor_bp = self.blueprints.find("sensor.other.collision")
            except KeyError:  # Vehicle-only blueprint dictionaries in offline fixtures.
                sensor_bp = None
            if self.instrument_all_scene_actors:
                check(sensor_bp is not None, "missing collision sensor for " + role)
            if sensor_bp is not None:
                self.scene_logs[role] = CollisionLog(self.run["name"] + ":" + role)
                with self.rpc_guard():
                    self.scene_sensors[role] = self.world.spawn_actor(sensor_bp, self.api.Transform(), attach_to=actor)
                    self.scene_sensors[role].listen(self.scene_logs[role])
        if self.instrument_all_scene_actors:
            self.run["scene_sensor_roles"] = sorted(self.scene_sensors)
        if model != PERSON:
            self.apply_controls([(actor, self.api.VehicleControl(hand_brake=True, brake=1.))])
        return actor

    def tick(self, controls=(), target_velocities=()):
        with self.rpc_guard():
            return self._tick_snapshot(controls, target_velocities)

    def actor_command(self, role, actor):
        if role != "pedestrian":
            return command(actor)
        control = actor.get_control()
        return dict(speed=control.speed, direction=xyz(control.direction), jump=control.jump)

    def _tick_snapshot(self, controls, target_velocities):
        self._rpc_stage = None
        if controls or target_velocities:
            cmds = [self.api.command.ApplyVehicleControl(actor.id, ctrl) for actor, ctrl in controls]
            cmds.extend(self.api.command.ApplyTargetVelocity(
                actor.id, actor.get_transform().get_forward_vector() * v)
                for actor, v in target_velocities)
            # CARLA 0.9.15 ApplyBatchCommandsSync holds the GIL across an inline
            # tick, blocking collision callbacks. Splitting the same server RPCs
            # lets world.tick() release the GIL while waiting for the frame.
            self._rpc_stage = "batch"
            responses = self.client.apply_batch_sync(cmds, False)
            check(all(not r.error for r in responses), "apply_batch_sync failed")
        self._rpc_stage = "tick"
        frame = self.world.tick()
        check(self.frame is None or type(frame) is int and frame == self.frame + 1, "skipped simulation frame")
        self._rpc_stage = "snapshot"
        snapshot = self.world.get_snapshot()
        check(frame == snapshot.frame, "lost ownership of world tick")
        result = self._record_snapshot(snapshot)
        self._rpc_stage = None
        return result

    def _record_snapshot(self, snapshot):
        frame = snapshot.frame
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
            row["command"] = self.actor_command(role, actor)
            rows.append(row)
        self.run["snapshots"].append(dict(frame=frame, timestamp=snapshot.timestamp.elapsed_seconds,
                                          actors=rows))
        self.frame = frame
        return frame

    def settle(self, initial_speed=0., rear_speed=None):
        for _ in range(24):
            self.tick()
        for role, actor in self.actors.items():
            if (role not in self.spawn_road_z or not callable(getattr(actor, "get_location", None))
                    or not callable(getattr(actor, "get_velocity", None))):
                continue
            z = getattr(actor.get_location(), "z", None)
            vz = getattr(actor.get_velocity(), "z", None)
            if (isinstance(z, (int, float)) and isinstance(vz, (int, float))
                    and not (z - self.spawn_road_z[role] >= -1. and abs(vz) <= 2.)):
                raise ActorFloorDrop("actor floor-drop during settle: " + role)
        residual = speed(self.ego)
        if .05 <= residual < .15:
            for _ in range(8):
                self.tick()
                residual = speed(self.ego)
                if residual < .05:
                    break
        if residual >= .05 and self.run.get("timeline", {}).get("observation_start_frame") is None:
            # Reject spawn overlaps before classifying a timeout as retryable.
            logs = (getattr(self, "log", None), *getattr(self, "scene_logs", {}).values())
            for log in logs:
                if log is not None:
                    log.drain()
            clear_settle_contacts(self)
            if not self.run.get("collisions") and not any(log.snapshot() for log in logs if log is not None):
                raise EgoSettleTimeout("ego failed to settle")
        check(residual < .05, "ego failed to settle")
        if initial_speed:
            moving = [a for role, a in self.actors.items() if role in ("ego", "rear")]
            # Allow the wheels to spin up before measuring the initial condition.
            targets = [(a, initial_speed if a is self.ego or rear_speed is None else rear_speed)
                       for a in moving]
            for _ in range(SPINUP_TICKS):
                self.tick([(a, self.api.VehicleControl()) for a in moving], targets)

    def launch(self, vehicle, velocity):
        with self.rpc_guard():
            vehicle.set_target_velocity(vehicle.get_transform().get_forward_vector() * velocity)

    def walk(self):
        direction = self.path[9].transform.get_right_vector() * -self.sign
        with self.rpc_guard():
            self.actors["pedestrian"].apply_control(self.api.WalkerControl(direction=direction, speed=2.2))

    def policy(self, mode, config=None):
        self.run["timeline"] = dict(observation_start_frame=self.frame)
        self.worker = WorkerProcessClient(self.worker_python)
        self.run["mode"] = mode
        self.run["config"] = dict(config or {})
        ack = self.worker.request(dict(cmd="reset", episode_id="episode", mode=mode,
                                       config=self.run["config"]))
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
            offsets += [(-.35, 0., 0.), (.35, 0., 0.), (0., -.35, 0.), (0., .35, 0.),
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
            # Only skip NONE hits that are positively attributed to ego's own
            # collider or the target actor's own UE4 self-collider/walker shell
            # (and never inside any third-party spawned actor). Every unattributed
            # NONE return stays in `solid` and blocks visibility conservatively.
            others = [a for a in self.actors.values() if a.id not in (self.ego.id, actor.id)]
            raw, skipped, solid = [], [], []
            ray_origin = getattr(self, "ray_origin", (0., 0.))
            ray_hits = cast_ray_global(self.api, self.world, origin, ray_end, ray_origin)
            if not ray_hits:
                refreshed = detect_largemap_ray_origin(self.api, self.world, self.ego)
                if refreshed != ray_origin:
                    self.ray_origin = refreshed
                    self.run["largemap_ray_origin"] = list(refreshed)
                    ray_hits = cast_ray_global(self.api, self.world, origin, ray_end, refreshed)
            for p in ray_hits:
                record = dict(label=str(p.label), point=xyz(p.location),
                              distance_m=origin.distance(p.location))
                raw.append(record)
                attr = (attribute_none_hit(self.ego, actor, others, p.location,
                                           getattr(self, "transparent_triggers", ()))
                        if record["label"] == "NONE" else None)
                if attr is not None:
                    skipped.append(dict(record, attribution=attr))
                else:
                    solid.append((record, p.location))
            first, hit = min(solid, key=lambda pair: pair[0]["distance_m"], default=(None, None))
            label = first["label"] if first else None
            # Equal-distance returns with conflicting labels cannot establish
            # visibility or full occlusion, regardless of callback order.
            ambiguous = any(r["label"] != label and math.isclose(
                r["distance_m"], first["distance_m"], abs_tol=1e-6) for r, _ in solid)
            blocker = self.actors.get("van")
            hits.append(dict(target=xyz(target), point=None if hit is None else xyz(hit),
                             label=label, raw_hits=raw, skipped_none_hits=skipped, ambiguous=ambiguous,
                             visible=not ambiguous and compatible_label(actor, label) and inside(actor, hit),
                             van_hit=not ambiguous and blocker is not None and compatible_label(blocker, label)
                             and inside(blocker, hit)))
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
        if not route:
            # Live callbacks are normally copied only at close. Count only
            # impacts within observation, never an early ground landing.
            start = self.run.get("timeline", {}).get("observation_start_frame")
            log = getattr(self, "log", None)
            if start is not None and log is not None:
                log.drain()
                self.run["collisions"] = [hit for hit in log.snapshot() if hit["frame"] >= start]
            if not self.run.get("collisions"):
                raise SampledRouteExit("ego left sampled route")
            self.run.update(post_collision_route_exit=True, post_collision_route_exit_frame=self.frame)
            raise PostCollisionRouteExit("ego left sampled route after collision")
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
                     speed_limit_mps=max(self.min_speed_limit_mps, (limit if limit > 0 else 50.) / 3.6),
                     curvature_inv_m=bend, red_light_stop_dist_m=stop)
        if getattr(self, "include_lane_geometry", False):
            lane_width = float(near.lane_width)
            box = ego.bounding_box
            state.update(
                lane_width_m=lane_width, left_boundary_m=-.5 * lane_width, right_boundary_m=.5 * lane_width,
                relative_heading_rad=math.radians(angle_delta(tf.rotation.yaw, near.transform.rotation.yaw)),
                ego_half_length_m=float(box.extent.x), ego_half_width_m=float(box.extent.y),
                ego_box_offset_x_m=float(box.location.x), ego_box_offset_y_m=float(box.location.y),
                ego_box_yaw_rad=math.radians(float(box.rotation.yaw)), geometry_source="map",
                geometry_valid=bool(lane_width > 0 and box.extent.x > 0 and box.extent.y > 0))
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

    def _confirm_timeout_frame_v44(self, prev_frame, step, offer, latency, *, rpc_stage):
        """Require the same owned frame on both sides of the callback drain."""
        self.applied_rpc_pending = True
        self.run["unobserved_final_rpc_effect"] = True
        try:
            set_timeout = getattr(self.client, "set_timeout", None)
            try:
                if callable(set_timeout):
                    set_timeout(15.)
                snapshot = self.world.get_snapshot()
                snap_frame = getattr(snapshot, "frame", None)
                if type(snap_frame) is not int:
                    return
                if snap_frame == prev_frame and rpc_stage in ("batch", "tick"):
                    effect = "not_applied"
                elif snap_frame == prev_frame + 1 and rpc_stage in ("tick", "snapshot"):
                    self._record_snapshot(snapshot)
                    _record_drive_feedback(self, prev_frame, step, offer, latency)
                    effect = "applied_and_observed"
                else:
                    return
                logs = (self.log, *self.scene_logs.values())
                drain_collision_logs(logs)
                post_frame = getattr(self.world.get_snapshot(), "frame", None)
                if (type(post_frame) is not int or post_frame != snap_frame
                        or any(hit["frame"] > snap_frame for log in logs for hit in log.snapshot())):
                    return
            finally:
                if callable(set_timeout):
                    set_timeout(rpc_timeout_s(180.))
            self.run.setdefault("server_confirmed_rpc_timeouts", []).append(
                dict(prev_frame=prev_frame, observed_frame=snap_frame, effect=effect))
        except Exception:
            # Failed recovery feedback leaves the original tick effect unconfirmed.
            self.worker_request_pending = False
            return
        self.applied_rpc_pending = False
        self.run.pop("unobserved_final_rpc_effect", None)

    def _start_history_v44(self):
        self._replay_stack = ExitStack()
        self._worker_history_v44 = _start_worker_history_v44(self.run, self.worker_python, self._replay_stack)
        self._verified_worker = self.worker

    def drive(self, step=None, target_velocities=()):
        if step is None:
            step, _ = self.observe()
        prev_frame = self.frame
        start = time.monotonic_ns()
        self.worker_request_pending = True
        offer = self.worker.request(step)
        latency = time.monotonic_ns() - start
        if getattr(self, "instrument_all_scene_actors", False):
            # Keep worker provenance through every pre-actuation check. Even a
            # transport-like error here must not enter CARLA timeout recovery.
            _verify_drive_trace_v44(self.run, step, offer)
            if not hasattr(self, "_worker_history_v44"):
                self._start_history_v44()
            if self.worker is not self._verified_worker:
                raise ValueError("worker replaced during episode with outstanding controller memory")
            self._worker_history_v44.observe(step, offer, live_offer=True)
        self.worker_request_pending = False
        selected = offer["u_selected"]
        queue = getattr(self, "actuation_queue", None)
        if queue is not None:
            queue.append(selected)
            selected = queue.popleft()
        self.applied_rpc_pending = True
        controls = [(self.ego, self.api.VehicleControl(**selected))]
        try:
            self.tick(controls, target_velocities)
        except (RuntimeError, TimeoutError) as exc:
            if (getattr(self, "instrument_all_scene_actors", False) and prev_frame is not None
                    and self.client is not None
                    and _drive_timeout_v44(type(exc).__name__, str(exc))):
                self._confirm_timeout_frame_v44(prev_frame, step, offer, latency,
                                                rpc_stage=getattr(self, "_rpc_stage", None))
            raise
        try:
            final = _record_drive_feedback(self, prev_frame, step, offer, latency)
        except Exception:
            if getattr(self, "instrument_all_scene_actors", False):
                self.run["unobserved_final_rpc_effect"] = True
            raise
        self.applied_rpc_pending = False
        return final

    def close(self, *, tick_world=False):
        """Keep a confirmed timeout provisional until the single cleanup tick."""
        timeouts = self.instrument_all_scene_actors and self.run.get("server_confirmed_rpc_timeouts")
        verified = not timeouts
        try:
            self._close_resources()
            if not (tick_world or timeouts) or not hasattr(self.world, "tick"):
                return
            if timeouts:
                # A timed-out drive may finish during sensor or actor teardown.
                confirmed = timeouts[-1]["observed_frame"]
                logs = (self.log, *self.scene_logs.values())
                try:
                    pre_frame = self.world.get_snapshot().frame
                    stable = (type(pre_frame) is int and pre_frame == confirmed
                              and not any(hit["frame"] > confirmed for log in logs for hit in log.snapshot()))
                except Exception:
                    stable = False
            post_frame = self.world.tick()
            if timeouts and stable:
                if type(post_frame) is not int:
                    post_frame = self.world.get_snapshot().frame
                verified = type(post_frame) is int and post_frame == confirmed + 1
        finally:
            # Also covers a skipped cleanup tick or a cleanup exception.
            if not verified:
                self.run["unobserved_final_rpc_effect"] = True
                self.applied_rpc_pending = True

    def _close_resources(self):
        # Attempt every cleanup even when a sensor or an individual actor has failed.
        failures = []
        self.callback_drain_complete = False

        def attempt(fn):
            try:
                if fn() is False:
                    failures.append("actor destruction returned false")
            except Exception as exc:
                failures.append(str(exc))

        def cleanup_rpc(fn):
            def guarded():
                with self.rpc_guard():
                    check(fn() is not False, "actor destruction returned false")
            attempt(guarded)

        sensors = list(self.scene_sensors.values())
        if self.sensor is not None:
            sensors.insert(0, self.sensor)
        logs = (self.log, *self.scene_logs.values())
        for sensor in sensors:
            cleanup_rpc(sensor.stop)
        attempt(lambda: drain_collision_logs(logs))
        for sensor in sensors:
            cleanup_rpc(sensor.destroy)
        if self.instrument_all_scene_actors:
            # A callback dispatched before stop can finish during destruction.
            # Freeze every /4 sensor before copying either channel.
            attempt(lambda: drain_collision_logs(logs))
            for log in logs:
                log.freeze()

        # A settle callback can arrive after observation begins. Recheck only
        # after all sensors stop, and finish cleanup even on a late overlap.
        overlap = None
        try:
            clear_settle_contacts(self)
        except RuntimeError as exc:
            overlap = exc
        roles = {actor_id: role for role, actor_id in self.run.get("actors", {}).items()}
        contacts = {}
        for role, log in self.scene_logs.items():
            for event in log.snapshot():
                other = event.get("other_actor_id")
                # Preserve malformed callbacks individually. An unhashable ID
                # must not interrupt cleanup or mask the overlap error.
                valid = type(other) is int
                key = (event["frame"], event["actor_id"], other) if valid else len(contacts)
                if key not in contacts:
                    contacts[key] = dict(event, actor_role=role, raw_event_count=0,
                                         other_role=roles.get(other, "external") if valid else "external")
                contacts[key]["raw_event_count"] += 1
                if self.instrument_all_scene_actors:
                    vector = event.get("normal_impulse")
                    if not is_impulse_vector_v44(vector):
                        failures.append("invalid scene contact impulse")
                        continue
                    contacts[key].setdefault("raw_impulses", []).append(list(vector))
        if self.instrument_all_scene_actors:
            for hit in contacts.values():
                hit.get("raw_impulses", []).sort()
        self.run["scene_contacts"] = list(contacts.values())
        if self.instrument_all_scene_actors:
            self.run["collisions"] = self.log.snapshot()
        drained = not failures and overlap is None
        if self.tm is not None:
            cleanup_rpc(lambda: self.actors["rear"].set_autopilot(False, self.tm.get_port()))
            cleanup_rpc(lambda: self.tm.set_synchronous_mode(False))
        for actor in reversed(list(self.actors.values())):
            cleanup_rpc(actor.destroy)

        def release_worker():
            # Shutdown can itself involve a worker RPC. Preserve a failed
            # request from the rollout, even if this release succeeds.
            pending = getattr(self, "worker_request_pending", False)
            self.worker_request_pending = True
            pool = getattr(self, "worker_pool", None)
            if pool is None:
                result = self.worker.close()
            else:
                worker, self.worker = self.worker, None
                result = pool.release(self.worker_python, self.worker_script, worker,
                                      healthy=self.worker_healthy and not failures and overlap is None)
            if result is not False:
                self.worker_request_pending = pending
            return result

        if self.worker is not None:
            attempt(release_worker)
        if getattr(self, "_replay_stack", None) is not None:
            attempt(self._replay_stack.close)
        if not self.instrument_all_scene_actors and "route_exit_frame" in self.run:
            # An already dispatched impact can finish during actor or worker teardown.
            # Recheck its clock before taking the final snapshot.
            attempt(self.log.drain)
            try:
                clear_settle_contacts(self)
            except RuntimeError as exc:
                overlap = exc
            drained = not failures and overlap is None
        if not self.instrument_all_scene_actors:
            self.run["collisions"] = self.log.snapshot()
        self.callback_drain_complete = (drained and not any(log.late_after_freeze for log in logs)
                                        and self.log.snapshot() == self.run["collisions"])
        if overlap is not None:
            raise overlap
        check(not failures, "cleanup failed: " + ", ".join(failures))


class Harness:
    def __init__(self, api, args, report):
        self.api, self.args = api, args
        self.client = api.Client(args.host, args.port)
        self.client.set_timeout(rpc_timeout_s(120.))
        report["client_version"] = self.client.get_client_version()
        report["server_version"] = self.client.get_server_version()
        for key in ("client_version", "server_version"):
            check(report[key].split("-")[0] == "0.9.15", "expected CARLA 0.9.15 " + key)
        self.world = self.client.get_world()
        road_map = self.world.get_map()
        occupied = [a.get_location() for a in self.world.get_actors()
                    if a.type_id.startswith(("vehicle.", "walker."))]
        self.path, self.sign = find_straight(road_map, occupied)
        self.transparent_triggers = verify_corridor_transparent_triggers(
            api, self.world, self.path, self.sign)
        report.update(map=road_map.name, side_sign=self.sign,
                      verified_transparent_triggers=self.transparent_triggers,
                      route=[xyz(w.transform.location) for w in self.path])

    @contextmanager
    def episode(self, name, *, reload_world=False, seed=SEED):
        run = dict(name=name, actors={}, models={}, snapshots=[], collisions=[], scene_contacts=[],
                   rays=[], decisions=[])
        self.runs.append(run)
        previous = self.world.get_settings()
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = DT
        settings.substepping = True
        settings.max_substep_delta_time = .01
        settings.max_substeps = 10
        try:
            if reload_world:
                check(not any(a.type_id.startswith(("vehicle.", "walker.", "sensor.", "controller."))
                              for a in self.world.get_actors()), "world reload requires an idle server")
                # CARLA 0.9.15 UE4 segfaults on reload_world(False) while synchronous_mode=True;
                # reload cleanly with reset_settings=True first, then apply synchronous fixed step.
                self.world = self.client.reload_world(True)
            self.world.apply_settings(settings)
            self.world.set_pedestrians_seed(seed)
            run.update(seed=seed, world_reloaded=reload_world)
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
        e.run["timeline"] = dict(observation_start_frame=e.frame)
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


def collision_sequence(run):
    """Align events by simulation tick and role across world-local IDs."""
    origin = run["decisions"][0]["frame"]
    roles = {actor_id: role for role, actor_id in run["actors"].items()}

    def role(actor_id):
        return roles.get(actor_id, "external:%s" % actor_id)

    return sorted((event["frame"] - origin, role(event["actor_id"]),
                   role(event["other_actor_id"]), tuple(event["normal_impulse"]))
                  for event in run["collisions"])


def f02(h):
    trials = []
    for seed in (SEED, SEED + 1):
        trajectories, pair = [], []
        for mode in ("base", "disabled_wrapper"):
            with h.episode("%s_%d" % (mode, seed), reload_world=True, seed=seed) as e:
                e.settle()
                e.policy(mode)
                positions = []
                for _ in range(40):
                    e.drive()
                    positions.append(xyz(e.ego.get_location()))
                trajectories.append(positions)
                pair.append(e.run)
        compare_prefix(*pair, 40)
        events = collision_sequence(pair[0])
        check(events == collision_sequence(pair[1]), "disabled wrapper changed collision sequence")
        error = max(math.dist(p, q) for p, q in zip(*trajectories))
        check(error < 1e-4, "disabled wrapper changed ego trajectory")
        check(math.dist(trajectories[0][0], trajectories[0][-1]) > 1., "no ego motion")
        trials.append(dict(seed=seed, max_pose_error_m=error, collision_sequence=events))
    return dict(ticks=40, max_pose_error_m=max(t["max_pose_error_m"] for t in trials), trials=trials)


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


def setup_hazard(e, rear_gap, ego_speed=12., rear_speed=12., config=None):
    e.spawn("van", VAN, 27., e.sign * 3.5)
    if rear_gap is not None:
        # Identical sedan box offsets cancel. Account for closing during spin-up.
        closing_speed = rear_speed - ego_speed
        closing = closing_speed * SPINUP_TICKS * DT
        e.spawn("rear", SEDAN, -rear_gap - closing - 2 * e.ego.bounding_box.extent.x)
    e.settle(ego_speed, rear_speed)
    e.policy("contingency", config=config)
    step, _ = e.observe()
    check(step["front_cues"], "no visible front cue")
    check(abs(step["ego"]["speed_mps"] - ego_speed) < .5, "ego launch speed out of range")
    if rear_gap is not None:
        tracks = step["visible_rear_tracks"]
        check(len(tracks) == 1 and abs(tracks[0]["gap_m"] - rear_gap) < .5
              and abs(tracks[0]["speed_mps"] - rear_speed) < .5
              and abs(tracks[0]["speed_mps"] - step["ego"]["speed_mps"] - closing_speed) < .5,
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


def crossing(e, distance, present=True, walker_y=3.5):
    e.spawn("van", VAN, distance - 4.5, e.sign * 3.5)
    if present:
        return e.spawn("pedestrian", PERSON, distance, e.sign * walker_y)


def f05(h):
    reveal = None
    launch_tick = 10
    for present in (True, False):
        with h.episode("present" if present else "absent") as e:
            walker = crossing(e, 29., present, walker_y=3.8)
            e.settle()
            e.policy("base")
            for i in range(60 if present else reveal + 1):
                step, visible = e.observe()
                if present:
                    check(e.actors["van"].id in visible, "van not visible")
                    rays = e.run["rays"][-1]
                    check(rays["frame"] == e.frame and rays["actor_id"] == walker.id
                          and len(rays["hits"]) == 7, "missing walker silhouette rays")
                    if walker.id in visible:
                        check(i > launch_tick, "walker visible before walking command took effect")
                        check(any(p["visible"] and p["label"] == "Pedestrians" for p in rays["hits"]),
                              "walker reveal lacks a pedestrian return")
                        reveal = i
                        e.run["first_los_frame"] = e.frame
                    else:
                        check(all(p["van_hit"] for p in rays["hits"]),
                              "missing full-van occlusion proof before reveal at tick %d" % i)
                    if i >= launch_tick:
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
            timeline = dict(e.run["timeline"], construction_frame=e.run["snapshots"][0]["frame"],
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
        e.run["timeline"] = dict(observation_start_frame=e.frame)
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
    check(history[39]["decel_mps2"] <= .5 and history[39]["brake"] == 0.,
          "follower already braking before pulse")
    pulse = history[40:]
    decels = [row["tick"] for row in pulse if row["decel_mps2"] > .5]
    # Allow one frame of actuation lag. An earlier unbraked coast cannot be
    # attributed to a later command, even if it produced the largest slowdown.
    braking = [(i, t) for t in decels for i in (t - 1, t)
               if i >= 0 and pulse[i]["brake"] > 0.]
    check(braking, "no measured follower braking")
    brake_ticks = [row["tick"] for row in pulse if row["brake"] > 0.]
    decel, brake = decels[0], brake_ticks[0]
    # Row 0 records the first *completed* step after the pulse command.
    return dict(decel_onset_tick=decel, brake_onset_tick=brake,
                rho_f_decel_est=(decel + 1) * DT, rho_f_brake_est=(brake + 1) * DT,
                reaction_ticks=brake + 1, rho_f_est=(brake + 1) * DT,
                b_f_est=max(pulse[t]["decel_mps2"] for _, t in braking))


F08_CONFIG = dict(ego_brake_mps2=6., ego_delay_s=.3, follower_brake_mps2=5., follower_delay_s=1.3)
F08_EGO_SPEED, F08_REAR_SPEED = 13., 14.


def stopping_tail(gap, ve, vf):
    """Independent F08 check. Both are moving at 2 s and the follower stops last."""
    be, re = F08_CONFIG["ego_brake_mps2"], F08_CONFIG["ego_delay_s"]
    bf, rf = F08_CONFIG["follower_brake_mps2"], F08_CONFIG["follower_delay_s"]
    check(vf > ve and 2. < re + ve / be < rf + vf / bf, "unexpected F08 launch state")
    at_two = gap + 2. * (ve - vf) - .5 * be * (2. - re)**2 + .5 * bf * (2. - rf)**2
    minimum = gap + ve * re + ve**2 / (2. * be) - vf * rf - vf**2 / (2. * bf)
    return dict(gap_at_2s_m=at_two, min_gap_m=minimum, min_time_s=rf + vf / bf)


def check_follower(speeds):
    """Bound actual speed on every post-tick sample, including onset and stop."""
    delay, decel = F08_CONFIG["follower_delay_s"], F08_CONFIG["follower_brake_mps2"]
    onset = round(delay / DT)
    stop = round((delay + F08_REAR_SPEED / decel) / DT)
    check(len(speeds) >= stop, "missing follower stopping tail")
    expected = [max(0., F08_REAR_SPEED - decel * max(0., (i + 1) * DT - delay))
                for i in range(len(speeds))]
    errors = [abs(v - target) for v, target in zip(speeds, expected)]
    check(all(error < .5 for error in errors), "follower speed outside tracking bound")
    brake_tick = next((i for i in range(1, stop) if speeds[i-1] - speeds[i] > .5 * decel * DT), None)
    check(brake_tick == onset and all(abs(v - F08_REAR_SPEED) < .2 for v in speeds[:onset]),
          "follower missed delayed braking onset")
    mean_decel = (speeds[onset - 1] - speeds[stop - 1]) / ((stop - onset) * DT)
    check(abs(mean_decel - decel) < .25, "follower deceleration outside tracking bound")
    return dict(follower_brake_tick=brake_tick, follower_mean_decel_mps2=mean_decel,
                max_speed_error_mps=max(errors),
                follower_stop_speed_mps=speeds[stop - 1])


def f08(h):
    results = {}
    for name, gap in (("tight", 18.), ("loose", 35.)):
        with h.episode(name) as e:
            step = setup_hazard(e, gap, F08_EGO_SPEED, F08_REAR_SPEED, config=F08_CONFIG)
            track = step["visible_rear_tracks"][0]
            nominal = stopping_tail(gap, F08_EGO_SPEED, F08_REAR_SPEED)
            observed = stopping_tail(track["gap_m"], step["ego"]["speed_mps"], track["speed_mps"])
            tail_valid = observed["min_gap_m"] < 0. if name == "tight" else observed["min_gap_m"] > 2.
            check(observed["gap_at_2s_m"] > 2. and tail_valid,
                  "launch does not distinguish the stopping tail in " + name)
            follower = e.actors["rear"]
            measured = []
            follower_speed = []
            # Both delays start at the first decision, even if ego vetoes the brake.
            # The first 26 ticks coast, then each step removes 0.25 m/s.
            delay = F08_CONFIG["follower_delay_s"]
            decel = F08_CONFIG["follower_brake_mps2"]
            for i in range(90):
                target = max(0., F08_REAR_SPEED - decel * max(0., (i + 1) * DT - delay))
                e.drive(step if i == 0 else None, target_velocities=[(follower, target)])
                measured.append(e.gap(follower))
                follower_speed.append(speed(follower))
            first = e.run["decisions"][0]["receipt"]
            check(math.isclose(first["rear_min_gap_m"], observed["min_gap_m"], abs_tol=1e-6),
                  "verifier missed the stopping tail in " + name)
            results[name] = dict(nominal=nominal, observed_launch=observed,
                                 predicted_min_gap_m=first["rear_min_gap_m"], measured_min_gap_m=min(measured),
                                 rear_feasible=first["rear_feasible"], applied_brake=first["u_applied"]["brake"],
                                 **check_follower(follower_speed))
        check(first["rear_feasible"] == (name == "loose"), "incorrect rear decision for " + name)
        if name == "tight":
            check(first["arbitration_reason"] == "rear_gap_reject" and
                  first["u_applied"]["brake"] < first["u_proposed"]["brake"],
                  "sharp braking was not vetoed")
        else:
            check(first["u_applied"]["brake"] > 0. and first["arbitration_reason"] == "preventive_braking",
                  "no preventive braking for loose follower")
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
