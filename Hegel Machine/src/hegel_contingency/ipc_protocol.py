"""hc-ipc/1. Shared stdlib-only wire format for the 3.8 evaluator and 3.10+ worker.

Every decision carries one frame of speed (ego), front (tracks and cues),
rear, lidar (side tracks) and route payloads. Times are episode-relative ns.
Tracks contain gap_m (unsigned bumper gap), speed_mps and optionally
lateral_m and kind (vehicle, occluder, pedestrian or cyclist). Local y is rightward.
Cues contain kind (occluder, crossing or hazard) and score in [0, 1].
Use make_step to bind these payloads to the five Packet records.

A step response is the offer before actuation. Send the observed Command
back in feedback for the final four controls, trace and next memory digest.
"""
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess


SCHEMA_VERSION = "hc-ipc/1"
_EGO = ("speed_mps", "accel_mps2", "yaw_rad", "lateral_offset_m", "speed_limit_mps",
        "curvature_inv_m", "red_light_stop_dist_m")
_EGO_OPTIONAL = (
    "lane_width_m", "left_boundary_m", "right_boundary_m", "relative_heading_rad",
    "ego_half_length_m", "ego_half_width_m", "ego_box_offset_x_m", "ego_box_offset_y_m",
    "ego_box_yaw_rad", "geometry_source", "geometry_valid",
)
_TRACKS = ("visible_front_tracks", "visible_rear_tracks", "visible_side_tracks")
_LISTS = _TRACKS + ("packets", "route_waypoints_local", "front_cues")
_encode = json.JSONEncoder(sort_keys=True, allow_nan=False, separators=(",", ":")).encode
_EMPTY_LIST_DIGEST = hashlib.sha256(b"[]").hexdigest()


def _canonical(obj):
    return _encode(obj)


def encode_msg(obj):
    if type(obj) is not dict:
        raise ValueError("expected a JSON object")
    return _canonical(obj) + "\n"


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate wire key")
    return obj


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("expected a finite number")
    return value


def decode_msg(line):
    obj = json.loads(line, object_pairs_hook=_object, parse_constant=_number,
                     parse_float=lambda s: _number(float(s)))
    if type(obj) is not dict:
        raise ValueError("expected a JSON object")
    return obj


def make_packet_digest(payload):
    if type(payload) is list and not payload:
        return _EMPTY_LIST_DIGEST
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def _channels(step):
    return {"speed": step["ego"],
            "front": {"tracks": step["visible_front_tracks"], "cues": step["front_cues"]},
            "rear": step["visible_rear_tracks"], "lidar": step["visible_side_tracks"],
            "route": step["route_waypoints_local"]}


def make_step(decision_ns, ego, visible_front_tracks, visible_rear_tracks,
              visible_side_tracks, route_waypoints_local, front_cues):
    """Synchronous, zero simulated latency. Wall time is recorded separately."""
    step = dict(cmd="step", decision_ns=decision_ns, ego=ego,
                visible_front_tracks=visible_front_tracks, visible_rear_tracks=visible_rear_tracks,
                visible_side_tracks=visible_side_tracks, route_waypoints_local=route_waypoints_local,
                front_cues=front_cues)
    step["packets"] = [
        dict(sensor=name, capture_ns=decision_ns, arrival_ns=decision_ns,
             digest=make_packet_digest(payload))
        for name, payload in _channels(step).items()
    ]
    return step


def _fields(obj, required, optional=()):
    if type(obj) is not dict or not set(required) <= obj.keys() <= set(required + optional):
        raise ValueError("missing or undeclared wire field")


def validate_step(step, *, last_ns=-1, seen=()):
    """Check causal arrivals and packet-bound features on both sides of the pipe."""
    _fields(step, ("cmd", "decision_ns", "ego") + _LISTS)
    if step["cmd"] != "step" or any(type(step[key]) is not list for key in _LISTS):
        raise ValueError("invalid step")
    decision = step["decision_ns"]
    if type(decision) is not int or decision <= last_ns:
        raise ValueError("expected increasing nonnegative integer decision time")
    ego = step["ego"]
    _fields(ego, _EGO, _EGO_OPTIONAL)
    for key, value in ego.items():
        if key == "red_light_stop_dist_m" and value is None:
            continue
        if key == "geometry_source":
            if value not in ("map", "perception"):
                raise ValueError("invalid lane geometry source")
            continue
        if key == "geometry_valid":
            if type(value) is not bool:
                raise ValueError("expected boolean geometry_valid")
            continue
        if _number(value) < 0 and key in ("speed_mps", "speed_limit_mps", "red_light_stop_dist_m"):
            raise ValueError("negative ego speed or distance")
        if key in ("lane_width_m", "ego_half_length_m", "ego_half_width_m") and value <= 0:
            raise ValueError("expected positive " + key)
    if "left_boundary_m" in ego and "right_boundary_m" in ego:
        left, right = ego["left_boundary_m"], ego["right_boundary_m"]
        if not left < 0. < right:
            raise ValueError("lane boundaries must straddle the centreline")
        if "lane_width_m" in ego and not math.isclose(
                right - left, ego["lane_width_m"], rel_tol=0., abs_tol=1e-3):
            raise ValueError("lane width does not match boundaries")
    for channel in _TRACKS:
        for track in step[channel]:
            _fields(track, ("gap_m", "speed_mps"), ("kind", "lateral_m"))
            if min(_number(track["gap_m"]), _number(track["speed_mps"])) < 0:
                raise ValueError("negative gap or track speed")
            _number(track.get("lateral_m", 0))
            if track.get("kind", "vehicle") not in ("vehicle", "pedestrian", "cyclist", "occluder"):
                raise ValueError("invalid track kind")
    for cue in step["front_cues"]:
        _fields(cue, ("kind", "score"))
        if cue["kind"] not in ("occluder", "crossing", "hazard") or not 0 <= _number(cue["score"]) <= 1:
            raise ValueError("invalid front cue")
    for point in step["route_waypoints_local"]:
        if type(point) is not list or len(point) != 2:
            raise ValueError("expected local waypoint [x,y]")
        _number(point[0])
        _number(point[1])
    channels = _channels(step)
    for packet in step["packets"]:
        _fields(packet, ("sensor", "capture_ns", "arrival_ns", "digest"))
        sensor = packet["sensor"]
        if (type(sensor) is not str or sensor not in channels
                or packet["digest"] != make_packet_digest(channels.pop(sensor))):
            raise ValueError("unexpected packet or payload digest mismatch")
        capture, arrival = packet["capture_ns"], packet["arrival_ns"]
        if (type(capture) is not int or type(arrival) is not int
                or not 0 <= capture <= arrival <= decision or arrival <= last_ns):
            raise ValueError("noncausal packet or stale arrival")
        if (sensor, capture) in seen:
            raise ValueError("duplicate sensor capture")
    if channels:
        raise ValueError("missing observation packet")


def validate_reset(message):
    """Validate a reset RPC on the evaluator side before writing to the pipe."""
    _fields(message, ("cmd", "episode_id", "mode", "config"))
    if (message["cmd"] != "reset"
            or type(message["episode_id"]) is not str or not message["episode_id"].strip()
            or type(message["mode"]) is not str or not message["mode"].strip()
            or type(message["config"]) is not dict):
        raise ValueError("invalid reset message")
    for key, value in message["config"].items():
        if type(key) is not str or not key.strip():
            raise ValueError("invalid config key")
        if type(value) in (int, float):
            _number(value)


def validate_feedback(message):
    """Validate an applied-control feedback RPC before writing to the pipe."""
    _fields(message, ("cmd", "applied"))
    if message["cmd"] != "feedback" or type(message["applied"]) is not dict:
        raise ValueError("invalid feedback message")
    applied = message["applied"]
    _fields(applied, ("throttle", "steer", "brake", "hand_brake", "reverse",
                      "manual_gear_shift", "gear"))
    if not 0. <= _number(applied["throttle"]) <= 1.:
        raise ValueError("throttle outside [0, 1]")
    if not -1. <= _number(applied["steer"]) <= 1.:
        raise ValueError("steer outside [-1, 1]")
    if not 0. <= _number(applied["brake"]) <= 1.:
        raise ValueError("brake outside [0, 1]")
    for flag in ("hand_brake", "reverse", "manual_gear_shift"):
        if type(applied[flag]) is not bool:
            raise ValueError("expected boolean control flag: " + flag)
    if type(applied["gear"]) is not int:
        raise ValueError("expected integer gear")


def validate_request(message, *, last_ns=-1, seen=()):
    """Validate every outbound worker RPC before serialization or transmission."""
    if type(message) is not dict or type(message.get("cmd")) is not str:
        raise ValueError("expected a request object with string cmd")
    cmd = message["cmd"]
    if cmd == "step":
        validate_step(message, last_ns=last_ns, seen=seen)
    elif cmd == "reset":
        validate_reset(message)
    elif cmd == "feedback":
        validate_feedback(message)
    elif cmd == "shutdown":
        if message != {"cmd": "shutdown"}:
            raise ValueError("invalid shutdown message")
    else:
        raise ValueError("unknown worker command: " + cmd)


def worker_environment():
    """Use the same allowlist for worker reset, backend discovery and preflight."""
    # -I ignores Python settings at startup but leaves them readable via os.environ.
    keys = ("PATH", "SYSTEMROOT", "HC_LATTICE_BACKEND", "HC_REQUIRE_NATIVE_BACKEND",
            "HC_NATIVE_CACHE_DIR")
    return {key: os.environ[key] for key in keys if key in os.environ}


class WorkerProcessClient:
    """One outstanding RPC. On timeout discard the whole pipe to prevent stale replies."""

    def __init__(self, worker_python, worker_script=None, timeout=10.0):
        if _number(timeout) <= 0:
            raise ValueError("expected positive timeout")
        if worker_script is None:
            worker_script = (Path(__file__).resolve().parents[2] / "scripts" /
                             "hegel_contingency" / "track_s_worker.py")
        self.timeout = timeout
        self._seen = set()
        self._last_ns = -1
        self.process = subprocess.Popen(
            [str(worker_python), "-I", "-B", "-u", str(worker_script)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
            env=worker_environment())
        self._io = ThreadPoolExecutor(max_workers=1)
        self._closed = False

    def _exchange(self, line):
        self.process.stdin.write(line)
        self.process.stdin.flush()
        reply = self.process.stdout.readline()
        if not reply.endswith("\n"):
            raise EOFError("worker terminated without a complete reply")
        return decode_msg(reply)

    def request(self, message, timeout=None):
        if self._closed:
            raise RuntimeError("worker closed")
        limit = self.timeout if timeout is None else _number(timeout)
        if limit <= 0:
            raise ValueError("expected positive timeout")
        validate_request(message, last_ns=self._last_ns, seen=self._seen)
        # The deadline covers blocked writes as well as incomplete JSON lines.
        future = self._io.submit(self._exchange, encode_msg(message))
        try:
            reply = future.result(timeout=limit)
        except FutureTimeout as exc:
            self._finish(kill=True)
            raise TimeoutError("policy worker timed out") from exc
        except BaseException:
            self._finish(kill=True)
            raise
        if reply.get("ok") is not True:
            raise RuntimeError(reply.get("error", "worker rejected message"))
        # Never advance the local clock for a rejected request.
        if message["cmd"] == "reset":
            self._seen.clear()
            self._last_ns = -1
        elif message["cmd"] == "step":
            self._seen.update((p["sensor"], p["capture_ns"]) for p in message["packets"])
            self._last_ns = message["decision_ns"]
        elif message["cmd"] == "shutdown":
            self._finish()
        return reply

    def _finish(self, kill=False):
        self._closed = True
        if kill and self.process.poll() is None:
            self.process.kill()
        try:
            self.process.wait(timeout=self.timeout)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        finally:
            self._io.shutdown(wait=True)
            self.process.stdin.close()
            self.process.stdout.close()

    def close(self):
        if not self._closed:
            try:
                self.request({"cmd": "shutdown"})
            finally:
                if not self._closed:
                    self._finish(kill=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
